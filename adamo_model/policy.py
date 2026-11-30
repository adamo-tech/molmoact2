import functools
import json

from lerobot.lerobot_types import TransitionKey
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.policies.molmoact2.molmoact2_hf_model import inference
from lerobot.policies.molmoact2.molmoact2_hf_model.modeling_molmoact2 import _cast_to_autocast_dtype
from lerobot.policies.molmoact2.processor_molmoact2 import MolmoAct2MaskedNormalizerProcessorStep, MolmoAct2PackInputsProcessorStep
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
import numpy
from runtime import model_storage
import torch
import torchvision
from transformers import BatchFeature

from adamo_model import compile_cache, model
from adamo_model.trainer import STATISTICS_FILE, TRAINABLE_FILE


MAX_GUIDANCE_WEIGHT = RTCConfig.max_guidance_weight
CONTEXT_LENGTH_MULTIPLE = 16


def capture_cuda_graph(function, pool):
    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())

    with torch.cuda.stream(warmup_stream):
        for _ in range(2):
            function()

    torch.cuda.current_stream().wait_stream(warmup_stream)
    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(graph, pool=pool, capture_error_mode="thread_local"):
        output = function()

    return graph, output


def bucketed(length):
    return -(-length // CONTEXT_LENGTH_MULTIPLE) * CONTEXT_LENGTH_MULTIPLE


def left_padded(batch, length, padding_values):
    return {
        key: torch.nn.functional.pad(value, (length - value.shape[-1], 0), value=padding_values[key]) if key in padding_values else value
        for key, value in batch.items()
    }


def trailing(batch, length, padding_values):
    return {key: value[:, -length:] if key in padding_values else value for key, value in batch.items()}


def batched_images(input_ids, pixel_values, image_token_pooling, image_grids, image_num_crops):
    patch_counts = image_num_crops * pixel_values.shape[1]
    pooled_counts = image_grids[:, :2].prod(dim=1) + image_grids[:, 2:].prod(dim=1)
    offsets = (patch_counts.cumsum(0) - patch_counts).repeat_interleave(pooled_counts, output_size=image_token_pooling.shape[0])
    return pixel_values[None], torch.where(image_token_pooling >= 0, image_token_pooling + offsets[:, None], image_token_pooling)[None]


def image_features(vision_backbone, images, token_pooling):
    images = (torch.clamp(torch.round((images.float() + 1.0) * 0.5 * 255.0), 0.0, 255.0) / 255.0 * 2.0 - 1.0).to(vision_backbone.dtype)
    features = vision_backbone.encode_image(images)
    is_valid = token_pooling >= 0
    to_pool = features.reshape(-1, features.shape[-1])[token_pooling.clip(0)] * is_valid.to(vision_backbone.dtype)[..., None]
    to_pool = to_pool.reshape(-1, token_pooling.shape[-1], to_pool.shape[-1])
    denominator = is_valid.view(-1, to_pool.shape[-2]).float().sum(-1)
    denominator = torch.where(denominator == 0, 1, denominator)
    query = to_pool.sum(-2, keepdim=True) / denominator[:, None, None].to(to_pool.dtype)
    pooled = vision_backbone.image_pooling_2d(query, to_pool, attn_mask=is_valid.reshape(-1, 1, 1, is_valid.shape[-1]))
    return vision_backbone.image_projector(pooled.reshape(-1, pooled.shape[-1]))


def input_embeddings(backbone, input_ids, images, token_pooling):
    input_ids = input_ids * (input_ids != -1).to(input_ids.dtype)
    embeddings = _cast_to_autocast_dtype(backbone.transformer.wte(input_ids))
    features = image_features(backbone.vision_backbone, images, token_pooling).to(embeddings.dtype)
    is_image_patch = input_ids == backbone.config.image_patch_id
    feature_indices = (is_image_patch.cumsum(-1) - 1).clamp(min=0)
    return torch.where(is_image_patch[..., None], embeddings + features[feature_indices], embeddings), features


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def make_cache_only_forward(block):
    attention = block.self_attn
    query_dim, key_dim, value_dim = attention.fused_dims
    key_value_weight = attention.att_proj.weight[query_dim:].contiguous()
    key_value_bias = None if attention.att_proj.bias is None else attention.att_proj.bias[query_dim:].contiguous()

    def forward(hidden_states, position_embeddings, past_key_values, cache_position, **arguments):
        keys, values = torch.nn.functional.linear(block.attn_norm(hidden_states), key_value_weight, key_value_bias).split(
            (key_dim, value_dim), dim=-1
        )
        shape = (*hidden_states.shape[:-1], -1, attention.head_dim)
        keys = attention.k_norm(keys.view(shape)).transpose(1, 2)
        cos, sin = position_embeddings
        keys = keys * cos.unsqueeze(1) + rotate_half(keys) * sin.unsqueeze(1)
        past_key_values.update(
            keys, values.view(shape).transpose(1, 2), attention.layer_idx, {"sin": sin, "cos": cos, "cache_position": cache_position}
        )
        return (hidden_states,)

    return forward


def guidance_weight(t):
    if t == 0:
        return MAX_GUIDANCE_WEIGHT

    return min((1 - t) / t * ((1 - t) ** 2 + t**2) / (1 - t) ** 2, MAX_GUIDANCE_WEIGHT)


class CudaImageProcessor:
    def __init__(self, image_processor):
        self.image_processor = image_processor
        self.layout_preprocess = image_processor.preprocess
        self.layouts = {}
        self.mean = torch.tensor(image_processor.image_mean, device="cuda")[:, None, None]
        self.std = torch.tensor(image_processor.image_std, device="cuda")[:, None, None]

    def patches(self, image):
        size, patch = self.image_processor.size["height"], self.image_processor.patch_size
        resized = torchvision.transforms.Resize([size, size], self.image_processor.resample, antialias=False)(image.permute(2, 0, 1))
        pixels = ((resized.float() / 255.0 - self.mean) / self.std).permute(1, 2, 0)
        return pixels.reshape(size // patch, patch, size // patch, patch, 3).permute(0, 2, 1, 3, 4).reshape(1, -1, patch * patch * 3)

    def preprocess(self, images, **settings):
        shapes = tuple(tuple(image.shape) for image in images)

        if shapes not in self.layouts:
            self.layouts[shapes] = self.layout_preprocess([numpy.zeros(shape, numpy.uint8) for shape in shapes], **settings)

        return BatchFeature({**self.layouts[shapes], "pixel_values": torch.cat([self.patches(image) for image in images])})


class MolmoAct2:
    def __init__(self, policy, preprocessor, postprocessor, statistics, mapping):
        self.policy = policy.eval().requires_grad_(False)

        for module in self.policy.modules():
            if isinstance(module, torch.nn.Linear):
                module.to(torch.bfloat16)

        self.backbone = self.policy._backbone()
        self.backbone.vision_backbone.encode_image = torch.compile(self.backbone.vision_backbone.encode_image, fullgraph=True)
        for block in self.backbone.transformer.blocks[:-1]:
            block.forward = torch.compile(block.forward, dynamic=True)
        last_block = self.backbone.transformer.blocks[-1]
        last_block.forward = make_cache_only_forward(last_block)
        self.backbone.transformer.ln_f = torch.nn.Identity()
        self.backbone.build_batched_images = batched_images
        self.backbone.build_input_embeddings = functools.partial(input_embeddings, self.backbone)
        self.action_expert = self.backbone._require_action_expert()
        self.velocity = torch.compile(self.action_expert.forward_with_context, dynamic=True)
        self.step_count = int(self.backbone.config.flow_matching_num_steps)

        with torch.no_grad(), self.policy._autocast_context():
            timesteps = [torch.full((1,), index / self.step_count, device="cuda") for index in range(self.step_count)]
            self.modulations = self.action_expert.prepare_modulation_cache(timesteps)

        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        pack = next(step for step in preprocessor.steps if isinstance(step, MolmoAct2PackInputsProcessorStep))
        pack._extract_images = lambda observation, batch_size: [[observation[key][0] for key in pack._resolve_image_keys(observation)]]
        pack.processor.image_processor.preprocess = CudaImageProcessor(pack.processor.image_processor).preprocess
        pad_token_id = pack.processor.tokenizer.pad_token_id
        self.padding_values = {"input_ids": pad_token_id, "attention_mask": 0, "position_ids": 0, "token_type_ids": 0}
        self.longest_context_length = bucketed(
            pack._resolve_max_sequence_length(
                num_images=len(mapping["images"]),
                state_dim=len(statistics[OBS_STATE]["q01"]),
                action_dim=1,
                action_horizon=mapping["action_horizon"],
                include_discrete_action=False,
            )
        )
        self.normalizer = next(
            step for step in preprocessor.steps if isinstance(step, MolmoAct2MaskedNormalizerProcessorStep)
        )
        self.prefix_weights = RTCProcessor(RTCConfig()).get_prefix_weights
        self.state_statistics = statistics[OBS_STATE]
        self.empty_prefix = numpy.zeros((0, len(statistics[ACTION]["q01"])), numpy.float32)
        self.mapping = {name: mapping[name] for name in ("images", "state", "action", "frame_rate")}
        self.action_sizes = mapping.get("action_sizes")
        self.horizon = mapping["action_horizon"]
        self.refill_step_index = self.horizon // 2
        self.graphs = {}

    def normalized(self, actions):
        transition = {TransitionKey.ACTION: torch.from_numpy(actions[None]).to("cuda")}
        return self.normalizer(transition)[TransitionKey.ACTION].clamp(-1.0, 1.0)

    def mask(self, tensor, action_dim_is_pad):
        return self.backbone._mask_action_dim_tensor(
            tensor, action_dim_is_pad=action_dim_is_pad, enabled=self.policy.config.mask_action_dim_padding
        )

    def flow_inputs(self, batch, noise):
        model_inputs = self.policy._model_inputs(batch)
        input_ids, attention_mask = model_inputs.get("input_ids"), model_inputs.get("attention_mask")
        outputs = self.backbone(**model_inputs, use_cache=True, output_attentions=False, output_hidden_states=False)
        encoder_kv_states = self.backbone._extract_kv_states(outputs.past_key_values)
        encoder_attention_mask = self.policy._encoder_attention_mask_for_action_expert(
            input_ids=input_ids, attention_mask=attention_mask
        )
        depth_gate, depth_mask = self.backbone._depth_gate_from_condition(
            input_ids=input_ids, encoder_attention_mask=encoder_attention_mask, layer_kv_states=encoder_kv_states
        )
        encoder_kv_states = self.backbone._apply_depth_gate_to_layer_kv_states(encoder_kv_states, depth_mask, depth_gate)
        trajectory = self.mask(noise, batch["action_dim_is_pad"])
        context = self.action_expert.prepare_context(
            encoder_kv_states=encoder_kv_states,
            encoder_attention_mask=encoder_attention_mask,
            state_embeddings=None,
            batch_size=1,
            seq_len=self.horizon,
            device=trajectory.device,
            dtype=trajectory.dtype,
        )
        return inference._ActionFlowInputs(trajectory, context, self.modulations, batch["action_dim_is_pad"]), self.step_count

    def guided_flow(self, inputs, steps, prefix, weights):
        trajectory = inputs.trajectory

        for index in range(steps):
            t = index / steps
            modulation = inputs.modulations[index]
            v_t = self.mask(
                self.velocity(trajectory, modulation.conditioning, context=inputs.context, modulation=modulation),
                inputs.action_dim_is_pad,
            )
            correction = (prefix - trajectory - (1 - t) * v_t) * weights
            trajectory = self.mask(trajectory + (v_t + guidance_weight(t) * correction) / steps, inputs.action_dim_is_pad)

        return trajectory

    def padded_arguments(self, batch, noise, prefix, weights):
        return left_padded(batch, self.longest_context_length, self.padding_values), noise, prefix, weights

    def bucket_flow(self, batch, noise, prefix, weights):
        return self.guided_flow(*self.flow_inputs(batch, noise), prefix, weights)

    def capture_bucket(self, length):
        graph_batch, graph_noise, graph_prefix, graph_weights = self.graph_arguments
        bucket_batch = trailing(graph_batch, length, self.padding_values)
        flow = functools.partial(self.bucket_flow, bucket_batch, graph_noise, graph_prefix, graph_weights)
        graph, graph_output = capture_cuda_graph(flow, self.pool)
        self.graphs[length] = graph, self.graph_arguments, graph_output

    def capture_guided_flows(self, arguments, context_lengths):
        self.graph_arguments = torch.utils._pytree.tree_map(torch.clone, self.padded_arguments(*arguments))
        self.pool = torch.cuda.graph_pool_handle()

        for length in reversed(list(context_lengths)):
            self.capture_bucket(length)

        compile_cache.save_new()

    def replay_guided_flow(self, arguments):
        graph, graph_arguments, graph_output = self.graphs[bucketed(int(arguments[0]["attention_mask"].sum()))]
        torch.utils._pytree.tree_map(torch.Tensor.copy_, graph_arguments, self.padded_arguments(*arguments))
        graph.replay()
        return graph_output.clone()

    def guided_actions(self, batch, prefix, inference_delay, context_lengths=()):
        action_size = self.policy._output_action_dim(batch)

        with torch.no_grad(), self.policy._autocast_context():
            noise = torch.randn(1, self.horizon, self.backbone.config.max_action_dim, device="cuda")
            guided_prefix = torch.zeros_like(noise)
            guided_prefix[:, : len(prefix), :action_size] = self.normalized(prefix)
            weights = self.prefix_weights(inference_delay, len(prefix), self.horizon).to("cuda")[None, :, None]
            arguments = {**self.policy._model_inputs(batch), "action_dim_is_pad": batch["action_dim_is_pad"]}, noise, guided_prefix, weights

            if context_lengths:
                self.capture_guided_flows(arguments, context_lengths)
                return None

            trajectory = self.replay_guided_flow(arguments)

        return trajectory[:, :, :action_size].float()

    def preprocessed(self, observation, task):
        return self.preprocessor(
            {
                **model.batch({}, [model.clipped_passthrough(observation["state"], self.state_statistics)], [task]),
                **{model.IMAGE_PREFIX + key: image[None] for key, image in observation["images"].items()},
            }
        )

    def infer(self, observation, task, prefix=None, inference_delay=0, real_time_chunking=True):
        if not self.graphs:
            empty_task_batch = self.preprocessed(observation, "")
            shortest_context_length = bucketed(int(empty_task_batch["attention_mask"].sum()))
            context_lengths = range(shortest_context_length, self.longest_context_length + 1, CONTEXT_LENGTH_MULTIPLE)
            self.guided_actions(empty_task_batch, self.empty_prefix, 0, context_lengths)

        guiding_prefix = prefix if real_time_chunking and prefix is not None else self.empty_prefix
        actions = self.guided_actions(self.preprocessed(observation, task), guiding_prefix, inference_delay)
        return self.postprocessor(actions)[0].numpy()


def load(policy):
    compile_cache.load()

    if "model_weights" in policy:
        weights = model_storage.fetch(policy["model_weights"])
        mapping = json.loads((weights / "mapping.json").read_text())
        statistics = json.loads((weights / STATISTICS_FILE).read_text())
        molmoact2_policy, preprocessor, postprocessor = model.policy(
            model.checkpoint(model.CHECKPOINTS[mapping["base_model"]]), mapping, statistics, lora_rank=mapping["rank"]
        )
        model.load_trainable(molmoact2_policy, weights / TRAINABLE_FILE)
        molmoact2_policy.model = molmoact2_policy.model.merge_and_unload()
        return MolmoAct2(molmoact2_policy, preprocessor, postprocessor, statistics, mapping)

    checkpoint = model.checkpoint(policy["checkpoint"])
    metadata = model.tag_metadata(checkpoint, model.NORM_TAGS[policy["base_model"]])
    mapping = model.tag_mapping(policy["mapping"], metadata)
    statistics = model.tag_statistics(metadata)
    return MolmoAct2(*model.policy(checkpoint, mapping, statistics), statistics, mapping)
