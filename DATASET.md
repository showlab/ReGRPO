# ReGRPO Reflection-of-Thought (RoT) Dataset

Dataset documentation for the **Reflection-of-Thought (RoT)** training data released with our ECCV 2026 paper **ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents**.

- **HuggingFace Dataset**: [`Benjaminzzz/ReGRPO-RoT`](https://huggingface.co/datasets/Benjaminzzz/ReGRPO-RoT)
- **Released File**: `rot_train_clean.json` (16,552 records)
- **arXiv**: [arxiv.org/abs/2606.31392](https://arxiv.org/abs/2606.31392)
- **ECCV 2026 Paper**: [603.pdf](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/603.pdf)
- **Code Repository**: [`showlab/ReGRPO`](https://github.com/showlab/ReGRPO)
- **Project Page**: [binjiezhang.github.io/ReGRPO](https://binjiezhang.github.io/ReGRPO/)

---

## 1. Overview

The RoT dataset provides **Error -> Reflection -> Correction** training trajectories for multimodal tool-using agents. Each record is built from one successful trajectory in `MM-Traj` (`mat_train.json`, 21,168 clean trajectories from [`PengxiangLi/MAT`](https://huggingface.co/datasets/PengxiangLi/MAT)).

At one perturbable step of the trajectory, the Reflective Data Engine introduces a near-miss tool error and records:

1. a **failed action** (`Thought` + `Code` block with a corrupted argument, mismatched tool, missing context, or shifted visual target),
2. a grounded **failed observation** for that broken call,
3. a structured **Reflection-of-Thought** triplet (`ErrorType`, `Evidence`, `FixPlan`) whose `Evidence` quotes literal text from the failed observation, and
4. the **corrected action**, taken verbatim from the original clean trajectory.

The released file `rot_train_clean.json` contains **16,552 records** (37.0% multimodal with image references, 63.0% text-only) after filtering out records whose visual tokens exceed the 2048-token sequence limit during Qwen2-VL RL training.

---

## 2. Download and Preparation

### Option A: Automated Script

`regrpo/scripts/prepare_data.sh` downloads `rot_train_clean.json` from `Benjaminzzz/ReGRPO-RoT`, links `dataset/rot_train.json -> rot_train_clean.json`, downloads `mat_train.json` from `PengxiangLi/MAT` (unless `SKIP_MAT=1`), and runs `verify_rot.py`:

```bash
bash regrpo/scripts/prepare_data.sh
```

Override the dataset repository, output directory, or `MM-Traj` download with environment variables:

```bash
HF_DATASET_REPO=Benjaminzzz/ReGRPO-RoT DATA_DIR=dataset SKIP_MAT=1 bash regrpo/scripts/prepare_data.sh
```

### Option B: Direct HuggingFace CLI Download

```bash
huggingface-cli download Benjaminzzz/ReGRPO-RoT \
  rot_train_clean.json \
  --repo-type dataset \
  --local-dir dataset/

python -m regrpo.data.verify_rot --path dataset/rot_train_clean.json
```

---

## 3. Statistics (Paper Tables 4 and 5)

All counts below are computed over `rot_train_clean.json` (16,552 records; 6,123 multimodal [37.0%], 10,429 text-only [63.0%]).

### Error-Type Distribution (Table 4)

| `ErrorType` | Definition | Count | Share |
| --- | --- | ---: | ---: |
| `ArgInvalid` | Corrupts an argument of the tool call (path, query, object name, bounding box, size, or format). | 7,518 | 45.4% |
| `ToolMismatch` | Replaces the target tool with an unsuitable tool for the same intent. | 4,096 | 24.7% |
| `InfoInsufficient` | Drops or underspecifies necessary context so the tool cannot retrieve sufficient information. | 3,263 | 19.7% |
| `GroundingDrift` | Shifts the referenced visual region, object, or crop while keeping the tool call structure. | 1,675 | 10.1% |
| **Total** | | **16,552** | **100.0%** |

Per-tool feasibility rules (`regrpo/data/perturb.py`) restrict each error category to compatible tools: `GroundingDrift` applies only to vision/spatial tools (`visualizer`, `objectlocation`, `image_edit`, `facedetection`, `segmentation`), and `InfoInsufficient` applies to search, file, and VQA tools (`ask_search_agent`, `inspect_file_as_text`, `search`, `visualizer`). The terminal `final_answer` step is never perturbed. Because feasible categories are renormalized per step, image-only categories such as `GroundingDrift` occur in proportion to visual-tool steps in the source data.

### Perturbed Tool Distribution (Table 5)

| Tool | Share |
| --- | ---: |
| `ask_search_agent` | 32.1% |
| `visualizer` | 22.5% |
| `inspect_file_as_text` | 19.4% |
| `search` | 10.9% |
| `image_generator` | 5.9% |
| `objectlocation` | 3.8% |
| `facedetection` | 2.8% |
| `image_edit` | 1.9% |
| `segmentation` | 0.7% |

---

## 4. Record Schema

Each entry in `rot_train_clean.json` is a JSON object with five top-level fields (`regrpo/common/schema.py`):

| Field | Type | Description |
| --- | --- | --- |
| `id` | `str` | Unique identifier formatted as `<src_id>_rot_s<step_index>_<ErrorType>`. |
| `image` | `str \| dict` | Relative image path string, multi-image mapping `{"<image_NN>": "path", ...}`, or `{}` for text-only records. |
| `answer` | `str` | Ground-truth final answer from the source trajectory. |
| `conversations` | `list[dict]` | Alternating `{"role", "content"}` turns (`system`, `user`, `assistant`, ...). |
| `rot_meta` | `dict` | Metadata recording the perturbation, failure observation, reflection triplet, and corrected action. |

### `conversations` Structure

Roles alternate `system -> user -> assistant -> user -> ...`:

- `system`: agent system prompt specifying the toolbox and ReAct format.
- `user`: task instruction (with `<image>` placeholders and attachment path for multimodal examples).
- Any clean prefix steps preceding the perturbed step (`assistant` action and `user` observation pairs).
- `assistant`: the **failed action** (`Thought:` + fenced `Code:` block).
- `user`: `[OUTPUT OF STEP k] -> Observation:\n<failed_observation>`.
- `assistant`: the **Reflection and correction target turn**:

  ```text
  Reflection:
  - ErrorType: <ErrorType>
  - Evidence: <quoted phrase from failed_observation>
  - FixPlan: <actionable recovery plan>
  <corrected action: Thought + Code>
  ```

- Remaining clean observations and subsequent steps through `final_answer(...)`.

### `rot_meta` Fields

| Field | Type | Description |
| --- | --- | --- |
| `src_id` | `str` | Source trajectory identifier from `mat_train.json`. |
| `step_index` | `int` | 0-based index of the perturbed assistant step. |
| `error_type` | `str` | One of `ArgInvalid`, `ToolMismatch`, `InfoInsufficient`, `GroundingDrift`. |
| `failed_action` | `str` | Perturbed `Thought` + `Code` action. |
| `failed_observation` | `str` | Grounded failure observation for the perturbed step. |
| `reflection` | `dict` | `{error_type, evidence, fix_plan}` where `evidence` is grounded in `failed_observation`. |
| `corrected_action` | `str` | Original ground-truth `Thought` + `Code` step from `mat_train.json`. |
| `final_answer` | `str` | Ground-truth trajectory answer (mirrors top-level `answer`). |

### Example Record

Long fields shortened for readability (`oMLuIzNF_rot_s0_InfoInsufficient`):

```json
{
  "id": "oMLuIzNF_rot_s0_InfoInsufficient",
  "image": "coco/train2017/000000016161.jpg",
  "answer": "The image contains bananas and an orange.",
  "conversations": [
    {"role": "system", "content": "You are an expert assistant who can solve any task using code blobs. ..."},
    {"role": "user", "content": "<image>\nTask: Can you identify the fruits in this image? Please describe them.\n Attachment: data/tongagent/coco/train2017/000000016161.jpg;"},
    {"role": "assistant", "content": "Thought: I will use the `visualizer` tool to analyze the image, but I will not specify which file to open or what to look for in detail.\n\nCode:\n```py\nfruit_identification = visualizer(question=\"What is in this picture?\", image_path=None)\nprint(fruit_identification)\n```"},
    {"role": "user", "content": "[OUTPUT OF STEP 0] -> Observation:\nThe image content cannot be determined because no valid image path was provided."},
    {"role": "assistant", "content": "Reflection:\n- ErrorType: InfoInsufficient\n- Evidence: no valid image path was provided\n- FixPlan: Include the correct image_path (\"data/tongagent/coco/train2017/000000016161.jpg\") and a specific question about identifying the fruits.\nThought: I will use the `visualizer` tool to analyze the attached image and identify the types of fruits visible in it.\n\nCode:\n```py\nfruit_identification = visualizer(question=\"Can you identify the fruits in this image?\", image_path=\"data/tongagent/coco/train2017/000000016161.jpg\")\nprint(fruit_identification)\n```"},
    {"role": "user", "content": "[OUTPUT OF STEP 0] -> Observation:\nThe image contains bananas and an orange."},
    {"role": "assistant", "content": "Thought: I have identified the fruits in the image and will report the final answer.\n\nCode:\n```py\nfinal_answer(\"The image contains bananas and an orange.\")\n```"}
  ],
  "rot_meta": {
    "src_id": "oMLuIzNF",
    "step_index": 0,
    "error_type": "InfoInsufficient",
    "failed_action": "Thought: I will use the `visualizer` tool to analyze the image, but I will not specify which file to open or what to look for in detail.\n\nCode:\n```py\nfruit_identification = visualizer(question=\"What is in this picture?\", image_path=None)\nprint(fruit_identification)\n```",
    "failed_observation": "The image content cannot be determined because no valid image path was provided.",
    "reflection": {
      "error_type": "InfoInsufficient",
      "evidence": "no valid image path was provided",
      "fix_plan": "Include the correct image_path (\"data/tongagent/coco/train2017/000000016161.jpg\") and a specific question about identifying the fruits."
    },
    "corrected_action": "Thought: I will use the `visualizer` tool to analyze the attached image and identify the types of fruits visible in it.\n\nCode:\n```py\nfruit_identification = visualizer(question=\"Can you identify the fruits in this image?\", image_path=\"data/tongagent/coco/train2017/000000016161.jpg\")\nprint(fruit_identification)\n```",
    "final_answer": "The image contains bananas and an orange."
  }
}
```

---

## 5. Validation and SFT Conversion

### Validation

Run `regrpo/data/verify_rot.py` to check schema completeness, grounding, absence of label leakage, and SFT loss-mask alignment. The script exits non-zero if any check fails:

```bash
python -m regrpo.data.verify_rot --path dataset/rot_train_clean.json
```

Checks verified on every record:

1. `schema_invalid`: all required top-level, `rot_meta`, and `reflection` fields are present with valid `ErrorType` and alternating roles.
2. `duplicate_ids`: every record `id` is unique.
3. `ungrounded_evidence`: `reflection.evidence` cites literal or overlapping tokens from `failed_observation`.
4. `label_leaks`: `corrected_action` never appears before the reflection target turn.
5. `empty_corrected_code`: `corrected_action` contains a non-empty, parsable tool call.
6. `doubled_code_marker`: no duplicated `Code:` header markers before the fenced code block.
7. `failed_equals_corrected`: perturbed tool code differs from the corrected tool code.
8. `reflection_turn_missing`: an assistant turn beginning with `Reflection:` exists in `conversations`.
9. `rot_mask_empty`: the SFT loss-mask locator identifies a valid assistant target turn index.

### Conversion to Qwen2-VL SFT Format

Build the Stage-1 multimodal SFT dataset by mixing clean `MM-Traj` trajectories (`dataset/mat_train.json`) and RoT records (`dataset/rot_train_clean.json`) at a 50/50 ratio:

```bash
python -m regrpo.sft.convert_qwen_vl \
  --rot   dataset/rot_train_clean.json \
  --clean dataset/mat_train.json \
  --clean-ratio 0.5 \
  --out   dataset/qwen_vl_train.json
```

Each output entry carries `mask_policy` (`"clean"` trains all assistant turns; `"rot"` trains only the reflection-and-correction turn at `train_turn_index`).

---

## 6. Construction and Filtering

The dataset is built with `regrpo/data/build_rot.py` (`regrpo/configs/data_rot.yaml`):

1. Parse clean `MM-Traj` trajectories into tool steps (`regrpo/common/trajectory.py`).
2. Sample one perturbable step and one feasible `ErrorType` per trajectory (`regrpo/data/perturb.py`).
3. Query the teacher VLM (`regrpo/data/teacher_client.py`, `gpt-4o` by default) to generate the near-miss failure, failure observation, and structured reflection triplet, while keeping the original ground-truth action verbatim as `corrected_action`.
4. Check schema, AST tool calls, evidence grounding, and label leaks with automatic retries on invalid outputs (`regrpo/data/quality.py`).
5. Filter out records whose visual `<|image_pad|>` tokens would be clipped under the `max_len = 2048` Qwen2-VL RL sequence length, keeping visual tokens aligned with encoder features during training.

---

## 7. Upstream Data and Licensing

The RoT annotations, reflection triplets, and metadata in `rot_train_clean.json` are released under the **MIT License** (Copyright (c) 2026 Binjie Zhang, Show Lab, National University of Singapore).

Third-party images referenced by relative path in the `image` field are **not** redistributed here. Users training multimodal models must obtain image files directly from their original sources and comply with each dataset's license:

| Upstream Dataset | Role / Path Prefix | Reference / License Terms |
| --- | --- | --- |
| **MM-Traj (`PengxiangLi/MAT`)** | Source clean trajectories (`mat_train.json`) and TongAgent VQA pool (`data/`) | [HuggingFace: PengxiangLi/MAT](https://huggingface.co/datasets/PengxiangLi/MAT) (MAT-Agent terms) |
| **COCO (`train2017`)** | Natural images (`coco/`) | [cocodataset.org](https://cocodataset.org/) (CC BY 4.0 annotations; Flickr terms for images) |
| **SAM / SA-1B** | Segmentation images (`sam/`) | [ai.meta.com/datasets/segment-anything](https://ai.meta.com/datasets/segment-anything/) (SA-1B Research License) |
| **LLaVA** | Multimodal pretraining images (`llava/`) | [LLaVA-Pretrain](https://huggingface.co/datasets/liuhaotian/LLaVA-Pretrain) (CC3M / upstream terms) |
| **ChartQA** | Chart reasoning images (`chartqa/`) | [vis-nlp/ChartQA](https://github.com/vis-nlp/ChartQA) (GPL-3.0 / upstream terms) |
| **TextVQA** | Scene-text VQA images (`textvqa/`) | [textvqa.org](https://textvqa.org/) (CC BY 4.0 / OpenImages terms) |
| **ShareTextVQA** | Scene-text images (`share_textvqa/`) | Upstream ShareGPT4V / TextVQA terms |
| **WikiArt** | Artwork images (`wikiart/`) | [WikiArt](https://www.wikiart.org/) (non-commercial research / upstream terms) |
| **Web-Celebrity** | Celebrity recognition images (`web-celebrity/`) | Upstream research dataset terms |
| **Web-Landmark** | Landmark recognition images (`web-landmark/`) | Upstream research dataset terms |

---

## 8. Citation

```bibtex
@inproceedings{zhang2026regrpo,
  title     = {ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents},
  author    = {Zhang, Binjie and Shou, Mike Zheng},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026}
}
```
