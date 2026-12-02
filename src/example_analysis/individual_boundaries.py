import os
import sys
from types import SimpleNamespace
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms.functional as TF
PROJECT_ROOT = "/users/PAS2912/yusenpeng/DRIP"
sys.path.insert(0, PROJECT_ROOT)
from src.LLaVA_wrapper.llava_local.model.multimodal_encoder.clip_encoder import CLIPVisionTower
from src.boundary_visual_LLaVA import load_img_with_processor, overlay_llava_drip_boundaries, build_llava_drip_vision_tower, overlay_llava_fixed_boundaries

from src.LLaVA_wrapper.llava_local.model.multimodal_encoder.siglip_encoder import SiglipVisionTower
from src.boundary_visual_LLaVA import build_llava_siglip_vision_tower



def visualize_single_image(
    model: CLIPVisionTower,
    drip: bool,
    image_path,
    save_path: str,
    alpha=0.4,
    titles=None,
    verbose=False,
    figsize=(10,10),
    dpi=300,
    title_fontsize=12,
):

    overlays = []
    num_boundary_patches_list = []
    soft_masks = []


    img_tensor = load_img_with_processor(image_path, model.image_processor)
    if drip:
        overlay_pil, hard_mask, soft_mask, num_boundary_patches = overlay_llava_drip_boundaries(
            model,
            img_tensor,
            alpha=alpha,
            verbose=verbose,
        )
    else:
        overlay_pil, hard_mask, soft_mask, num_boundary_patches = overlay_llava_fixed_boundaries(
            model,
            img_tensor,
            alpha=alpha,
            verbose=verbose,
        )
    overlays.append(overlay_pil)
    num_boundary_patches_list.append(int(num_boundary_patches))
    soft_masks.append(soft_mask)

    # create a single figure
    fig, axes = plt.subplots(1, 1, figsize=figsize, dpi=dpi)
    axes.imshow(overlays[0])
    axes.axis('off')
    if titles is not None:
        axes.set_title(f"{titles[0]}\nNum Boundary Patches: {num_boundary_patches_list[0]}", fontsize=title_fontsize)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    if verbose:
        print(f"Saved visualization to {save_path}")

    segment_lengths = get_segment_lengths(hard_mask)
    assert len(segment_lengths) == int(num_boundary_patches), (
        f"Expected {num_boundary_patches} segments, "
        f"but obtained {len(segment_lengths)}"
    )
    return segment_lengths




def get_segment_lengths(hard_mask):
    """
    Compute the number of original patches represented
    by each compressed visual token.

    Each boundary marks the END of a segment.
    """
    if torch.is_tensor(hard_mask):
        hard_mask = hard_mask.detach().cpu().numpy()

    hard_mask = np.asarray(hard_mask).reshape(-1)

    # Locate segment endpoints
    boundary_indices = np.flatnonzero(hard_mask == 1)

    # Include the first segment by prepending -1
    segment_lengths = np.diff(
        np.concatenate(([-1], boundary_indices))
    )

    return segment_lengths


def plot_variable_lengths(
    drip_lengths,
    fixed_lengths,
    save_path,
    figsize=(4.5, 2.5),
    dpi=300,
):
    """
    Compare visual token length distributions between
    fixed pooling and DRIP/VLVLM.
    """

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    drip_lengths = np.asarray(drip_lengths)
    fixed_lengths = np.asarray(fixed_lengths)

    max_length = int(max(
        drip_lengths.max(),
        fixed_lengths.max()
    ))

    bins = np.arange(0.5, max_length + 1.5, 1)

    # Fixed pooling distribution
    ax.hist(
        fixed_lengths,
        bins=bins,
        color="#B22222",
        alpha=0.35,
        edgecolor="#B22222",
        linewidth=1.5,
        linestyle="--",
        label="Fixed pooling",
        zorder=2,
    )

    # VLVLM distribution
    ax.hist(
        drip_lengths,
        bins=bins,
        color="#4A7C35",
        alpha=0.85,
        edgecolor="white",
        linewidth=0.5,
        label="VLVLM (ours)",
        zorder=3,
    )

    ax.set_xlabel("Visual token length (# patches)")
    ax.set_ylabel("Frequency")

    # Integer-valued x-axis
    tick_step = max(1, int(np.ceil(max_length / 8)))
    ax.set_xticks(
        np.arange(1, max_length + 1, tick_step)
    )
    ax.set_xlim(0.5, max_length + 0.5)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.2,
        zorder=0,
    )

    ax.legend(
        frameon=False,
        loc="upper right",
    )

    plt.tight_layout()

    fig.savefig(
        save_path,
        dpi=dpi,
        bbox_inches="tight",
        transparent=True,
    )

    # Also save vector graphics for the paper
    fig.savefig(
        os.path.splitext(save_path)[0] + ".pdf",
        bbox_inches="tight",
        transparent=True,
    )

    plt.close(fig)

    for name, lengths in [
        ("Fixed pooling", fixed_lengths),
        ("VLVLM", drip_lengths),
    ]:
        print(f"\n{name}:")
        print(f"  Number of tokens: {len(lengths)}")
        print(f"  Patches covered:  {lengths.sum()}")
        print(f"  Mean length:      {lengths.mean():.2f}")
        print(f"  Std length:       {lengths.std():.2f}")
        print(f"  Min length:       {lengths.min()}")
        print(f"  Max length:       {lengths.max()}")

    print(f"\nSaved distribution to {save_path}")




"""
  {
    "question_id": "0e3431ee46f0b6c4",
    "image_id": "0e3431ee46f0b6c4",
    "question": "what are those giant red letters saying?",
    "drip_prediction": "Air-y",
    "drip_score": 0.0,
    "fixed_prediction": "Airy",
    "fixed_score": 1.0
  },
  {
    "question_id": "01b54ac75f9e41e9",
    "image_id": "01b54ac75f9e41e9",
    "question": "whats the title of the pink book furthest to the left?",
    "drip_prediction": "Saved by grace",
    "drip_score": 0.0,
    "fixed_prediction": "Cake days",
    "fixed_score": 1.0
  },
  {
    "question_id": "096c5a920933f198",
    "image_id": "096c5a920933f198",
    "question": "what kind of beer is this?",
    "drip_prediction": "Asahi",
    "drip_score": 0.0,
    "fixed_prediction": "All malt",
    "fixed_score": 0.9
  },


"""


if __name__ == "__main__":
    IMAGE_ID = "0021804a9f9d5db6" # license plate (4x)
    IMAGE_ID = "05fab8d9991ca41c" # store (4x)

    IMAGE_ID = "00e8e5e79255536f" # license plate (8x)
    IMAGE_ID = "05b9e8bb174bc788" # jersey (8x)

    IMAGE_ID = "0031bff54b02c9c1" # visa (10x)
    IMAGE_ID = "09a49bc5cf58b847" # theater (10x)

    IMAGE_ID = "0e3431ee46f0b6c4" # giant red letters (4x) - fails, sensitive to noise
    IMAGE_ID = "01b54ac75f9e41e9" # pink book furthest to the left (4x) - fails, sensitive to vertical orientation
    IMAGE_ID = "096c5a920933f198" # beer (4x) - fails, sensitive to ambiguious question

    IMAGE_ID = "000037"

    MERGE_STRATEGY = "DRIP" # "DRIP" or "DRIP-H"
    # DRIP_WEIGHT_PATH = "/fs/scratch/PAS2836/yusenpeng_checkpoint/LLaVA_7B_DRIP_4x_finetune_train_lora/drip.bin"
    # DRIP_WEIGHT_PATH = "/fs/scratch/PAS2836/yusenpeng_checkpoint/LLaVA_7B_DRIP_8x_finetune_train_lora/drip.bin"
    # DRIP_WEIGHT_PATH = "/fs/scratch/PAS2836/yusenpeng_checkpoint/LLaVA_7B_DRIP_10x_finetune_train_lora/drip.bin"

    
    
    # DRIP_WEIGHT_PATH = "/fs/scratch/PAS2836/yusenpeng_checkpoint/LLaVA_7B_DRIP_4x_pretrain_NEW_DOWN_temp001_train_full/drip.bin"
    # DRIP_WEIGHT_PATH = "/fs/scratch/PAS2836/yusenpeng_checkpoint/LLaVA_7B_DRIP_8x_pretrain_NEW_DOWN_temp10_train_full/drip.bin"
    DRIP_WEIGHT_PATH = "/fs/scratch/PAS2836/yusenpeng_checkpoint/LLaVA_7B_DRIP_10x_pretrain_NEW_DOWN_temp10_train_full/drip.bin"
    COMPRESSION_RATE = 0.1



    device = "cuda" if torch.cuda.is_available() else "cpu"


    if "siglip" in DRIP_WEIGHT_PATH.lower():
        model = build_llava_siglip_vision_tower(
            vision_tower_name="google/siglip2-large-patch16-384",
            mm_vision_select_layer=-1,
            mm_vision_select_feature="patch",
            compression_rate=COMPRESSION_RATE,
            drip_weight_path=DRIP_WEIGHT_PATH,
            merge_strategy=MERGE_STRATEGY,
            device=device,
        )
    else:
        model = build_llava_drip_vision_tower(
            vision_tower_name="openai/clip-vit-large-patch14-336",
            mm_vision_select_layer=-1,
            mm_vision_select_feature="patch",
            compression_rate=COMPRESSION_RATE,
            drip_weight_path=DRIP_WEIGHT_PATH,
            merge_strategy=MERGE_STRATEGY,
            device=device,
        )


    ############### ORIGINAL CLIP analysis ################
    # image_path = f"/users/PAS2912/yusenpeng/DRIP/src/example_analysis/TextVQA_results/original_images_new_downsample/{IMAGE_ID}.jpg"
    
    image_path = f"/users/PAS2912/yusenpeng/DRIP/src/example_analysis/TextVQA_results/failure_case/{IMAGE_ID}.jpg"

    image_path = "/users/PAS2912/yusenpeng/DRIP/src/example_analysis/TextVQA_results/original_images/082f5ae635a90152.jpg"

    save_path = f"/users/PAS2912/yusenpeng/DRIP/src/example_analysis/TextVQA_results/boundary_maps/{IMAGE_ID}_DRIP_overlay.png"
    drip_lengths = visualize_single_image(model, drip=True, image_path=image_path, save_path=save_path, alpha=0.4, verbose=True)
    save_path = f"/users/PAS2912/yusenpeng/DRIP/src/example_analysis/TextVQA_results/boundary_maps/{IMAGE_ID}_FIXED_overlay.png"
    fixed_lengths = visualize_single_image(model, drip=False, image_path=image_path, save_path=save_path, alpha=0.4, verbose=True)

    # ============================================================
    # Variable-length distribution
    # ============================================================

    plot_variable_lengths(
        drip_lengths=drip_lengths,
        fixed_lengths=fixed_lengths,
        save_path=f"/users/PAS2912/yusenpeng/DRIP/src/example_analysis/TextVQA_results/boundary_maps/{IMAGE_ID}_length_distribution.png",
        figsize=(4.5, 2.5),
        dpi=600,
    )


    ################ Teaser Image generation ################
    # image_path = f"/users/PAS2912/yusenpeng/DRIP/src/example_analysis/MME_results/original_images/MME_example.jpg"
    # save_path = f"/users/PAS2912/yusenpeng/DRIP/src/example_analysis/MME_results/boundary_maps/MME_example_DRIP_overlay.png"
    # visualize_single_image(model, drip=True, image_path=image_path, save_path=save_path, alpha=0.4, verbose=True)
    # save_path = f"/users/PAS2912/yusenpeng/DRIP/src/example_analysis/MME_results/boundary_maps/MME_example_FIXED_overlay.png"
    # visualize_single_image(model, drip=False, image_path=image_path, save_path=save_path, alpha=0.4, verbose=True)


    ################ SigLIP2 analysis ################

    # image_path = f"/users/PAS2912/yusenpeng/DRIP/src/example_analysis/TextVQA_results/siglip_diagnose_cases/{IMAGE_ID}.jpg"
    # if "new_downsample" in DRIP_WEIGHT_PATH.lower():
    #     save_path = f"/users/PAS2912/yusenpeng/DRIP/src/example_analysis/TextVQA_results/siglip_boundary_maps/{IMAGE_ID}_NEW_overlay.png"
    # else:
    #     save_path = f"/users/PAS2912/yusenpeng/DRIP/src/example_analysis/TextVQA_results/siglip_boundary_maps/{IMAGE_ID}_OLD_overlay.png"
    # visualize_single_image(model, drip=True, image_path=image_path, save_path=save_path, alpha=0.4, verbose=True)


