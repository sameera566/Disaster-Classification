
# Disaster Situation Report Classification

## Project Overview
This project uses Deep Learning and DistilBERT to classify disaster-related situation reports into 11 categories.

## Model
- Model: DistilBERT
- Pre-trained model: distilbert-base-uncased
- Number of classes: 11
- Maximum sequence length: 128
- Epochs: 5
- Optimizer: AdamW
- Loss Function: CrossEntropyLoss

## Disaster Categories
1. Agriculture and Crops
2. Deaths and Missing Persons
3. Education Facilities Damage
4. Health Facilities Damage
5. Housing and Building Damage
6. Injuries and Casualties
7. Livestock Losses
8. Population Affected and Displaced
9. Relief Items and Camps
10. Response and Restoration
11. Road and Transport Damage

## Dataset
- Training samples: 2,152
- Validation samples: 476
- Testing samples: 486
- Total samples: 3,114

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 28.60% |
| Macro Precision | 33.29% |
| Macro Recall | 29.36% |
| Macro F1-Score | 27.17% |

## Technologies Used
- Python
- PyTorch
- Hugging Face Transformers
- DistilBERT
- Streamlit

## Hugging Face Model
[Disaster-DistilBERT](https://huggingface.co/sameera123-2026/Disaster-DistilBERT)

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Application
The Streamlit application accepts a disaster situation report and predicts its category.

## Limitations
The model has limited classification performance, particularly for some minority categories. Predictions should be reviewed by humans and must not be used as the sole basis for emergency decisions.
