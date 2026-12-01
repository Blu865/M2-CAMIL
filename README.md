# M2CAMIL

## Multimodal Histopathology Classification Using H&E, Ki67, and Clinical Features

Abstract：Accurate grading of gastrointestinal neuroendocrine neoplasms (NENs) is essential for treatment strategies, but remains challenging due to intratumoral heterogeneity and morphological overlap among high-grade subtypes. Although artificial intelligence (AI) has shown promise in pathological diagnosis, current approaches for NEN classification have primarily focused on predictive performance using single-modality information, whereas systematic investigations into the pathological features underlying AI predictions remain limited. We developed a multimodal pathological AI framework integrating hematoxylin and eosin morphology, Ki67 proliferation index, and clinical information for NENs grading and biomarker prediction. A total of 215 patients with gastrointestinal NENs from three independent medical centers were retrospectively included for model development and validation. Model interpretability was assessed by analyzing attention patterns and their relationship with histological compartments and established pathological criteria. The multimodal framework achieved high performance in four-tier NEN grading, with an internal area under the curve (AUC) of 0.9535 and external AUCs of 0.9390 and 0.8467. It also accurately distinguished neuroendocrine tumors from neuroendocrine carcinomas, achieving an internal AUC of 0.9896 and external AUCs of 0.9728 and 0.9502. The model further predicted Retinoblastoma and Tumor protein 53 status with AUCs of 0.9405 and 0.9750, respectively. Interpretability analysis demonstrated that model attention patterns corresponded to histological regions consistent with pathological diagnostic criteria. In a multi-reader study, the model achieved diagnostic performance comparable to experienced pathologists while reducing turnaround time by 80\%. The proposed multimodal AI framework achieves accurate and interpretable classification of gastrointestinal NENs, offering a promising strategy for reliable AI-assisted pathology and future clinical translation.

## Installation

The code is organized as follows:

```text
github_upload/
├── main.py
├── model/
│   └── M2-CAMIL.py
├── dataset/
│   └── dataset_generic.py
└── utils/
    └── core_utils.py
```

The model requires pre-extracted feature tensors in `.pt` format. The feature directory should follow this structure:

```text
feature_root/
├── HE/
│   └── pt_files/
│       ├── conch_v15/
│       └── titan/
└── KI67/
    └── pt_files/
        ├── conch_v15/
        └── madeleine/
```

## Training

Run the main.py from the `github_upload` directory.

The main training parameters can be modified through the command line:

- `--epochs`: number of training epochs
- `--learning_rate`: learning rate
- `--weight_decay`: weight decay
- `--seed`: random seed
- `--in_dim`: patch feature dimension
- `--slide_in_dim`: slide-level Ki67 feature dimension


## License

This code is available for non-commericial academic purposes.

## Reference


