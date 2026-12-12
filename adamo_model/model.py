import json
from pathlib import Path
import tempfile

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.molmoact2.configuration_molmoact2 import MolmoAct2Config
from lerobot.policies.molmoact2.molmoact2_hf_model.modeling_molmoact2 import MolmoAct2PreTrainedModel
from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy
from lerobot.policies.molmoact2.processor_molmoact2 import make_molmoact2_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_STATE
import numpy
from runtime import model_storage
from safetensors.torch import load_file
import torch


MolmoAct2PreTrainedModel._init_weights = lambda self, module: None

CHECKPOINTS = {
    "allenai/MolmoAct2": "hf://allenai/MolmoAct2@e432d85f6e039edca44afb93c262f3084ab72a9c",
    "allenai/MolmoAct2-BimanualYAM": "hf://allenai/MolmoAct2-BimanualYAM@8dcbed66f2380e4393189c303ea72488eb9e63c2",
    "allenai/MolmoAct2-DROID": "hf://allenai/MolmoAct2-DROID@d8c1abd8a27d8e859455bbe514df2bcc617db0fb",
    "allenai/MolmoAct2-SO100_101": "hf://allenai/MolmoAct2-SO100_101@152569fe57914d97be91055800035f54e250d009",
}
CHECKPOINT_CHECKSUMS = {
    CHECKPOINTS["allenai/MolmoAct2"]: "2a8557bec0012ad7c60d9ef1196229f35f6c38aa968f5df8ae8f771f6a5b96e3",
    CHECKPOINTS["allenai/MolmoAct2-BimanualYAM"]: "9a1d6482a679a7f88af5a5025d688edfb4fa2bc652f748395b45782135ea5e29",
    CHECKPOINTS["allenai/MolmoAct2-DROID"]: "3e5888684c04287a8ea576beafaa6653ce0bb69f497cc89b4a4948d13ca3e5f4",
    CHECKPOINTS["allenai/MolmoAct2-SO100_101"]: "0f8d915e758cdaa34d9ce83f01b6389cc400f1a86d3cf2aef588fb488da73905",
}
NORM_TAGS = {
    "allenai/MolmoAct2-BimanualYAM": "yam_dual_molmoact2",
    "allenai/MolmoAct2-DROID": "franka_droid",
    "allenai/MolmoAct2-SO100_101": "so100_so101_molmoact2",
}
HOSTED_NORM_TAGS = {**NORM_TAGS, "allenai/MolmoAct2": "franka_droid"}
ACTION_HORIZON = 30
MAX_ACTION_SIZE = MolmoAct2Config.expected_max_action_dim
IMAGE_PREFIX = "observation.images."
IMAGE_SIZE = 378
CONTROL_MODE = "absolute joint pose"
PEFT_PREFIX = "model.base_model.model."
LORA_A_SUFFIX = ".lora_A.default.weight"
LORA_B_SUFFIX = ".lora_B.default.weight"


def checkpoint(uri):
    return model_storage.fetch(uri, CHECKPOINT_CHECKSUMS[uri])


def uploaded_checkpoint(uri, base_model, norm_tag):
    upload_directory = model_storage.fetch(uri)
    base_directory = checkpoint(CHECKPOINTS[base_model])
    norm_stats = json.loads((upload_directory / "norm_stats.json").read_text())
    config = json.loads((upload_directory / "config.json").read_text())
    base_config = json.loads((base_directory / "config.json").read_text())
    code_keys = ("auto_map", "_name_or_path")
    changed_keys = sorted(
        key
        for key in config.keys() | base_config.keys()
        if key not in (*code_keys, "max_action_horizon", "transformers_version", "dtype") and config.get(key) != base_config.get(key)
    )

    if norm_stats["norm_mode"] != "q01_q99":
        raise ValueError(
            f"This checkpoint was trained with norm_mode {norm_stats['norm_mode']}, and hosted inference only runs q01_q99. Train with `--norm_mode q01_q99`, convert the checkpoint and upload it again."
        )

    if norm_tag not in norm_stats["metadata_by_tag"]:
        raise ValueError(
            f"norm_tag is {norm_tag}, and this checkpoint's norm_stats.json has {', '.join(norm_stats['metadata_by_tag'])}. Set norm_tag to one of them."
        )

    if changed_keys:
        raise ValueError(
            f"This checkpoint's {', '.join(changed_keys)} differ from {base_model}'s config.json. Hosted inference runs {base_model}'s architecture, tokenizer and prompt format, and only max_action_horizon may differ. Fine-tune {base_model} with the training script's default options, convert the checkpoint and upload it again."
        )

    uploaded_names = ("config.json", "norm_stats.json", "model.safetensors.index.json")
    checkpoint_directory = Path(tempfile.mkdtemp())
    files = [
        *(file for file in base_directory.iterdir() if file.suffix != ".safetensors" and file.name not in uploaded_names),
        upload_directory / "norm_stats.json",
        *upload_directory.glob("model*.safetensors*"),
    ]

    for file in files:
        (checkpoint_directory / file.name).symlink_to(file.resolve())

    (checkpoint_directory / "config.json").write_text(
        json.dumps(
            {
                **{key: value for key, value in config.items() if key not in code_keys},
                **{key: base_config[key] for key in code_keys if key in base_config},
            }
        )
    )
    return checkpoint_directory


def columns(episodes, keys):
    return numpy.vstack(
        [
            numpy.concatenate(
                [
                    numpy.asarray(episode[key], dtype=numpy.float32).reshape(len(episode[key]), -1)
                    for key in keys
                ],
                axis=1,
            )
            for episode in episodes
        ]
    )


def summary(values):
    minimum, maximum = numpy.min(values, axis=0), numpy.max(values, axis=0)
    q01, q99 = numpy.quantile(values, 0.01, axis=0), numpy.quantile(values, 0.99, axis=0)
    is_flat = q01 == q99
    return {
        "min": minimum.tolist(),
        "max": maximum.tolist(),
        "mean": numpy.mean(values, axis=0).tolist(),
        "std": numpy.std(values, axis=0).tolist(),
        "q01": numpy.where(is_flat, minimum, q01).tolist(),
        "q99": numpy.where(is_flat, maximum, q99).tolist(),
        "mask": [True] * values.shape[1],
    }


def statistics(episodes, mapping):
    return {
        OBS_STATE: summary(columns(episodes, mapping["state"])),
        ACTION: summary(columns(episodes, mapping["action"])),
    }


def tag_metadata(checkpoint_directory, norm_tag):
    return json.loads((checkpoint_directory / "norm_stats.json").read_text())["metadata_by_tag"][norm_tag]


def tag_mapping(mapping, metadata):
    if metadata["camera_keys"] and len(mapping["images"]) != len(metadata["camera_keys"]):
        raise ValueError(
            f"This robot's pretrained cameras are {', '.join(key.removeprefix(IMAGE_PREFIX) for key in metadata['camera_keys'])}, in that order, and the mapping has {len(mapping['images'])} images."
        )

    return {
        **mapping,
        "setup_type": metadata["setup_type"],
        "control_mode": metadata["control_mode"],
        "action_horizon": metadata["action_horizon"],
    }


def tag_statistics(metadata):
    return {
        key: {name: value for name, value in metadata[stats_key].items() if name != "names"}
        for key, stats_key in ((OBS_STATE, "state_stats"), (ACTION, "action_stats"))
    }


def prompt_setup(parts):
    arm_sides = {part["side"] for part in parts if part["kind"] == "joints"}
    return {
        "setup_type": "bimanual robotic arms" if len(arm_sides) == 2 else "single robotic arm",
        "control_mode": CONTROL_MODE,
    }


def policy_config(checkpoint_directory, mapping, statistics, lora_rank=None, is_training=False):
    image_keys = [IMAGE_PREFIX + key for key in mapping["images"]]
    return MolmoAct2Config(
        checkpoint_path=str(checkpoint_directory),
        chunk_size=mapping["action_horizon"],
        n_action_steps=mapping["action_horizon"],
        setup_type=mapping["setup_type"],
        control_mode=mapping["control_mode"],
        image_keys=image_keys,
        input_features={
            **{
                key: PolicyFeature(type=FeatureType.VISUAL, shape=(3, IMAGE_SIZE, IMAGE_SIZE))
                for key in image_keys
            },
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(len(statistics[OBS_STATE]["q01"]),)),
        },
        output_features={
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(len(statistics[ACTION]["q01"]),))
        },
        train_mode_vlm="lora" if lora_rank else "fft",
        lora_rank=lora_rank or MolmoAct2Config.lora_rank,
        gradient_checkpointing=is_training,
        compile_model=is_training,
        device="cuda",
    )


def processors(checkpoint_directory, mapping, statistics):
    return make_molmoact2_pre_post_processors(policy_config(checkpoint_directory, mapping, statistics), dataset_stats=statistics)


def policy(checkpoint_directory, mapping, statistics, lora_rank=None, is_training=False):
    config = policy_config(checkpoint_directory, mapping, statistics, lora_rank, is_training)
    preprocessor, postprocessor = make_molmoact2_pre_post_processors(config, dataset_stats=statistics)
    return MolmoAct2Policy(config).to("cuda"), preprocessor, postprocessor


@torch.no_grad()
def load_trainable(molmoact2_policy, path):
    trainable = load_file(path, device="cuda")

    for name, parameter in molmoact2_policy.named_parameters():
        if parameter.requires_grad:
            parameter.copy_(trainable[name])


@torch.no_grad()
def copy_checkpoint(molmoact2_policy, checkpoint_directory):
    targets = molmoact2_policy.model.state_dict()

    for path in checkpoint_directory.glob("model*.safetensors"):
        for name, value in load_file(path, device="cuda").items():
            if name in targets:
                targets[name].copy_(value)


@torch.no_grad()
def merge_trainable(molmoact2_policy, path, lora_rank):
    trainable = load_file(path, device="cuda")
    lora_scaling = MolmoAct2Config.lora_alpha / lora_rank

    for name, value in trainable.items():
        target_name = "model." + name.removeprefix(PEFT_PREFIX)

        if name.endswith(LORA_A_SUFFIX):
            weight = molmoact2_policy.get_parameter(target_name.removesuffix(LORA_A_SUFFIX) + ".weight")
            weight += trainable[name.removesuffix(LORA_A_SUFFIX) + LORA_B_SUFFIX] @ value * lora_scaling
        elif not name.endswith(LORA_B_SUFFIX):
            molmoact2_policy.get_parameter(target_name).copy_(value)


def clipped_passthrough(values, feature_statistics):
    return numpy.where(feature_statistics["mask"], values, numpy.clip(values, -1.0, 1.0))


def batch(images, states, prompts):
    return {
        **{IMAGE_PREFIX + key: numpy.stack(values) for key, values in images.items()},
        OBS_STATE: torch.from_numpy(numpy.stack(states)),
        "task": prompts,
    }
