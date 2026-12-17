# Medical QA with Reinforcement Learning (GRPO) – PubMedQA

**Lab 04 – GenAI ING5 2026/2027**  
University Kasdi Merbah – Ouargla (FNTIC)

## Task

Given a medical **question** and its research-paper **context**, the model answers **yes / no / maybe**.

- **Base model:** [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- **Method:** GRPO (Group Relative Policy Optimization) with LoRA, using TRL + PEFT.
- **Reward:** 1 if the final answer is correct, 0 otherwise.
- **Hardware:** Free Google Colab T4 GPU.

## Dataset

PubMedQA (`pqa_labeled`, 1000 expert-labelled questions), split with seed 42:

| Split | Size |
|---|---:|
| Train | 700 |
| Validation | 100 |
| Test | 200 |

Test label distribution: yes 52% / no 36% / maybe 12%.

## Experiments Log

One hyperparameter changed per run, with 100 GRPO steps each.

**Baseline configuration:**
- Learning rate: 2e-5
- Generations per prompt: 8
- LoRA rank: 16
- KL coefficient (beta): 0.0

Validation accuracy before RL: **0.220**.

| Run | Change | Validation Accuracy |
|---|---|---:|
| base | Baseline configuration | 0.58 |
| lr_1e-5 | Learning rate: 2e-5 → 1e-5 | 0.59 |
| lr_5e-5 | Learning rate: 2e-5 → 5e-5 | 0.57 |
| gen_4 | Generations: 8 → 4 | 0.57 |
| rank_32 | LoRA rank: 16 → 32 | 0.58 |
| **beta_0.04** | **KL coefficient: 0.0 → 0.04** | **0.60** |

**Best validation setup:** `beta_0.04`

Full experiment log: `experiments_log.csv`.

## Reward Curves

The following figure shows the GRPO reward curves for all experiments.

![GRPO Reward Curves](reward_curves.png)

## Results

Test evaluation on 200 questions:

| Model | Test Accuracy |
|---|---:|
| Majority class (always "yes") | 0.515 |
| Base model (before RL) | 0.245 |
| **GRPO (beta_0.04, after RL)** | **0.540** |

### Analysis

- Accuracy improved from 0.245 to 0.540 (+29.5 percentage points).
- Much of this improvement comes from learning the required output format and producing a clear yes/no/maybe answer.
- The tuned model is only slightly above the majority-class baseline (0.540 vs 0.515), meaning it has not yet learned strong medical reasoning.
- Differences between the six experiments (0.57–0.60) are small and may be within statistical noise because the validation set contains only 100 questions.
- Limitations include the small 0.5B model, only 100 training steps, and a generation limit of 64 tokens.

## Examples

Five examples from the test set (3 correct, 2 incorrect):

| # | Question | Gold | Prediction | Result |
|---|---|---|---|---|
| 1 | Is eligibility for a chemotherapy protocol a good prognostic factor for invasive bladder cancer after radical cystectomy? | yes | yes | ✅ |
| 2 | Does the SCL 90-R obsessive-compulsive dimension identify cognitive impairments? | yes | yes | ✅ |
| 3 | Does Residency Selection Criteria Predict Performance in Orthopaedic Surgery Residency? | yes | yes | ✅ |
| 4 | Delayed imaging in routine CT examinations of the abdomen and pelvis: is it worth the additional cost of radiation and time? | no | yes | ❌ |
| 5 | Is it possible to stop treatment with nucleos(t)ide analogs in patients with e-antigen negative chronic hepatitis B? | maybe | yes | ❌ |

### Observations

- **Example 2:** The prediction is correct, but the reasoning does not support the answer.
- **Example 4:** The model's reasoning indicates no significant improvement from delayed imaging, but its final answer contradicts that reasoning.
- **Example 5:** The correct answer is maybe, reflecting uncertainty in the evidence. The model tends to predict yes.

These examples show that a correct prediction does not necessarily mean the reasoning is correct.

## Links

- 🤗 **Trained Model:** [Hugging Face Model](https://huggingface.co/khaled-rahma21/qwen2.5-0.5b-pubmedqa-grpo)
- 💻 **GitHub Repository:** [pubmedqa-grpo](https://github.com/khaled-rahma/pubmedqa-grpo)
- 🎥 **Demo Video (1 min):** [Watch the demo on Google Drive](https://drive.google.com/file/d/1vpr0n8GBN6bWvRWq_DnkruPO-8Z8TQ1R/view?usp=drivesdk)
- 🌐 **Live Application:** Not available (run locally).

## How to Run the Web App

The application downloads the trained model from Hugging Face Hub and runs on CPU. A GPU is not required.

### 1. Clone the repository

```bash
git clone https://github.com/khaled-rahma/pubmedqa-grpo.git
cd pubmedqa-grpo
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the application

```bash
streamlit run app.py
```

If the `streamlit` command is not recognized (e.g. on Windows), use:

```bash
python -m streamlit run app.py
```

Then open the following URL in your browser:

`http://localhost:8501`

Enter a medical question, paste the research-paper context (abstract), and click **Answer**.

The first run may take longer because the model needs to be downloaded.

## Repository Structure

| File | Description |
|---|---|
| `app.py` | Streamlit web application |
| `requirements.txt` | Python dependencies |
| `tp4genai.ipynb` | Executed training notebook (reward curves, before/after metrics, experiments log) |
| `reward_curves.png` | GRPO reward curves for all experiments |
| `experiments_log.csv` | Hyperparameter experiment log |
| `README.md` | Project documentation |

## Author

**Khaled Rahma**

University Kasdi Merbah – Ouargla  
FNTIC – GenAI ING5 – 2026/2027

---

**Disclaimer:** This is an academic student project and is not intended to provide medical advice.