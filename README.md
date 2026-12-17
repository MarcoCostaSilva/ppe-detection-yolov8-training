<h1 align="center">PPE Detection with YOLOv8<br>Detecção de Equipamentos de Proteção Individual com YOLOv8</h1>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white"></a>
  <a href="https://docs.ultralytics.com/"><img alt="Ultralytics YOLOv8" src="https://img.shields.io/badge/Ultralytics-YOLOv8-111F68?style=flat"></a>
  <a href="https://huggingface.co/marco1988/ppe-detection-yolov8"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-modelo%20%2F%20model-FFD21E?style=flat&logo=huggingface&logoColor=black"></a>
  <a href="https://universe.roboflow.com"><img alt="Roboflow" src="https://img.shields.io/badge/Roboflow-dataset-6706CE?style=flat"></a>
  <a href="https://www.kaggle.com/"><img alt="Kaggle" src="https://img.shields.io/badge/Kaggle-Notebooks-20BEFF?style=flat&logo=kaggle&logoColor=white"></a>
  <a href="https://jupyter.org/"><img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white"></a>
  <a href="https://docs.pytest.org/"><img alt="pytest" src="https://img.shields.io/badge/pytest-0A9EDC?style=flat&logo=pytest&logoColor=white"></a>
  <img alt="Git" src="https://img.shields.io/badge/Git-F05032?style=flat&logo=git&logoColor=white">
  <img alt="GitHub" src="https://img.shields.io/badge/GitHub-181717?style=flat&logo=github&logoColor=white">
</p>

<p align="center"><a href="#português-pt-br">Português</a> | <a href="#english">English</a></p>

<p align="center">
  <img src="docs/images/resultados_pt.png" width="95%" alt="Resumo do projeto: 7.035 imagens, YOLOv8s, 32 épocas, mAP50 de 98,5% em helmet, 96,5% em head e 3,8% em person">
</p>

---

## Português (PT-BR)

Sistema de **detecção automatizada de Equipamentos de Proteção Individual (EPI)** por visão computacional, focado em verificar a **conformidade de uso de capacete** em ambientes industriais. O modelo é um **YOLOv8s** pré-treinado no COCO e ajustado (fine-tuning) para três classes: `helmet` (capacete), `head` (cabeça sem capacete, ou seja, violação de segurança) e `person` (pessoa). O modelo treinado está publicado no **Hugging Face Hub**.

### Sumário

- [Visão geral](#visão-geral)
- [Resultados](#resultados)
- [Dataset](#dataset)
- [Configuração de treino](#configuração-de-treino)
- [Análise do desbalanceamento](#análise-do-desbalanceamento)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Como usar](#como-usar)
- [Testes](#testes)
- [Limitações](#limitações)
- [Possíveis melhorias](#possíveis-melhorias)
- [Recursos](#recursos)
- [Autor](#autor)
- [Contato](#contato)

### Visão geral

**Contexto.** Ambientes industriais críticos, como canteiros de obra, mineração e instalações de óleo e gás, exigem monitoramento constante do uso correto de EPIs. A não conformidade, como um trabalhador sem capacete, é uma das principais causas de acidentes evitáveis nesses setores.

**O que foi feito**

- Curadoria e análise crítica do dataset público Hard Hat Workers (7.035 imagens)
- Fine-tuning de um YOLOv8s pré-treinado (COCO) por 50 épocas, com parada antecipada na época 32
- Avaliação das métricas por classe (precision, recall, mAP50 e mAP50-95)
- Identificação de uma limitação por desbalanceamento de classes, com análise de causa raiz
- Testes unitários para o pipeline de inferência
- Modelo publicado no Hugging Face Hub, para reprodutibilidade

<p align="center">
  <img src="docs/images/pipeline_pt.png" width="95%" alt="Fluxo do projeto: dataset, análise exploratória, fine-tuning, avaliação e publicação">
</p>

### Resultados

| Classe | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| `head` | 0,932 | 0,931 | **0,965** | 0,670 |
| `helmet` | 0,962 | 0,952 | **0,985** | 0,678 |
| `person` | 1,000 | 0,000 | 0,038 | 0,021 |

<p align="center">
  <img src="docs/images/desempenho_classes_pt.png" width="85%" alt="Desempenho por classe: precision, recall, mAP50 e mAP50-95 para helmet, head e person">
</p>

> **Sobre a classe `person`.** O dataset tem forte desbalanceamento: apenas 450 instâncias de `person` no treino, contra 13.919 de `helmet` e 4.612 de `head`. Essa sub-representação explica o desempenho insuficiente nessa classe. Como o objetivo principal é a conformidade de uso de EPI (capacete sim ou não), as classes relevantes, `head` e `helmet`, atingiram mAP50 acima de 96%, o que valida a abordagem.

**Curvas de treino e matriz de confusão normalizada** (arquivos do repositório do modelo no Hugging Face):

<table align="center">
  <tr>
    <td align="center" width="50%"><img src="https://huggingface.co/marco1988/ppe-detection-yolov8/resolve/main/results.png" alt="Curvas de treino do YOLOv8s"></td>
    <td align="center" width="50%"><img src="https://huggingface.co/marco1988/ppe-detection-yolov8/resolve/main/confusion_matrix_normalized.png" alt="Matriz de confusão normalizada"></td>
  </tr>
  <tr>
    <td align="center"><sub>Curvas de treino</sub></td>
    <td align="center"><sub>Matriz de confusão normalizada</sub></td>
  </tr>
</table>

### Dataset

| Item | Detalhe |
|---|---|
| Nome | Hard Hat Workers Computer Vision Model |
| Fonte | [Roboflow Universe](https://universe.roboflow.com), por Northeastern University, China |
| Versão usada | v10 (`raw_AllClasses`, sem augmentation artificial) |
| Imagens | 7.035 (4.916 treino, 1.413 validação e 706 teste) |
| Classes | `head`, `helmet`, `person` |
| Licença | Public Domain |

<p align="center">
  <img src="docs/images/distribuicao_dados_pt.png" width="95%" alt="Instâncias por classe no treino e imagens por partição do dataset">
</p>

### Configuração de treino

| Parâmetro | Valor |
|---|---|
| Arquitetura | YOLOv8s, pré-treinado no COCO |
| Épocas | 50 (parada antecipada na época 32) |
| Tamanho da imagem | 640×640 |
| Batch size | 16 |
| Otimizador | AdamW (automático) |
| Patience | 15 |
| Plataforma | Kaggle Notebooks (Tesla T4) |
| Tempo de treino | cerca de 1h11min |

### Análise do desbalanceamento

A análise exploratória (EDA) mostrou desde o início um desbalanceamento significativo entre as classes, nas 18.981 instâncias do conjunto de treino:

- `helmet`: 13.919 caixas delimitadoras (73,3%)
- `head`: 4.612 caixas delimitadoras (24,3%)
- `person`: 450 caixas delimitadoras (2,4%)

Essa distribuição é esperada em datasets reais de segurança do trabalho: a maioria dos trabalhadores fotografados está em conformidade (usando capacete), e a classe `person` tem papel secundário e contextual no dataset original. A matriz de confusão confirma que 100% das instâncias de `person` foram confundidas com o fundo (background). Isso indica que o problema é de **representatividade dos dados**, e não de configuração do treino.

<p align="center">
  <img src="docs/images/exemplos_vs_map_pt.png" width="70%" alt="Relação entre o número de instâncias no treino e o mAP50 por classe">
</p>

### Estrutura do repositório

```text
ppe-detection-yolov8-training/
├── README.md
├── requirements.txt
├── notebooks/
│   └── ppe-detection-yolov8-training.ipynb   # pipeline completo de treino
├── src/
│   ├── __init__.py
│   ├── inference.py                          # script de inferência standalone
│   └── utils.py                              # funções auxiliares e de desenho
├── tests/
│   ├── __init__.py
│   └── test_inference.py                     # testes unitários
└── docs/images/                              # figuras e cards (PT/EN)
```

Os pesos e os artefatos de treino ficam no Hugging Face (`marco1988/ppe-detection-yolov8`): `best.pt` (pesos treinados), `results.png` (curvas de treino) e `confusion_matrix_normalized.png` (matriz de confusão).

### Como usar

```bash
pip install -r requirements.txt
```

```python
from src.inference import load_model, run_inference
from src.utils import draw_detections

model = load_model()
image, boxes, confs = run_inference(model, "caminho/para/imagem.jpg")
```

Ou pela linha de comando:

```bash
python src/inference.py --image caminho/para/imagem.jpg --output resultado.jpg
```

### Testes

```bash
pytest tests/ -v
```

Os testes cobrem a lógica de desenho das detecções e a contagem de violações de segurança, **sem depender de GPU nem de download do modelo**. Por isso rodam rápido em qualquer ambiente, inclusive em CI/CD.

### Limitações

- A classe `person` não é detectada de forma confiável (recall de 0,000 e mAP50 de 0,038), por ter só 450 instâncias no treino. O modelo não deve ser usado para contar ou localizar pessoas.
- O foco é a conformidade de capacete (`helmet` e `head`). Outros EPIs, como colete, luvas e óculos, não fazem parte do escopo.
- O dataset vem de uma única fonte (Hard Hat Workers, Northeastern University, China). O desempenho em outros ambientes, câmeras e condições de iluminação não foi avaliado.
- O sistema é um apoio à decisão e não substitui a supervisão de segurança do trabalho.

### Possíveis melhorias

- Combinar com um segundo dataset focado em detecção de pessoas, para reforçar a classe `person`
- Aplicar oversampling ou class weighting para mitigar o desbalanceamento
- Testar arquiteturas maiores (YOLOv8m), se for preciso mais precisão
- Adicionar CI/CD (GitHub Actions) para rodar os testes a cada push
- Containerizar a aplicação com Docker para facilitar o deploy

### Recursos

| Recurso | Link |
|---|---|
| Pesos do modelo (Hugging Face) | [marco1988/ppe-detection-yolov8](https://huggingface.co/marco1988/ppe-detection-yolov8) |
| Dataset (Roboflow) | Hard Hat Workers, Northeastern University, China |
| Notebook | `notebooks/ppe-detection-yolov8-training.ipynb` |
| Framework | [Ultralytics YOLOv8](https://docs.ultralytics.com/) |

### Autor

Marco Aurélio Costa da Silva

### Contato

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=flat&logo=linkedin&logoColor=white)](https://linkedin.com/in/marco-costadasilva)
[![Email](https://img.shields.io/badge/Email-D14836?style=flat&logo=gmail&logoColor=white)](mailto:marco.dev.data@gmail.com)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat&logo=github&logoColor=white)](https://github.com/MarcoCostaSilva)
[![Lattes](https://img.shields.io/badge/Lattes-CNPq-blue?style=flat)](https://lattes.cnpq.br/8887305754672433)
[![Portfólio](https://img.shields.io/badge/Portf%C3%B3lio-050D1A?style=flat&logo=githubpages&logoColor=00C8FF)](https://marcocostasilva.github.io)

<p align="right"><a href="#português-pt-br">↑ Voltar ao topo</a></p>

---

## English

An **automated Personal Protective Equipment (PPE) detection system** based on computer vision, focused on checking **helmet-wearing compliance** in industrial environments. The model is a **YOLOv8s** pretrained on COCO and fine-tuned for three classes: `helmet`, `head` (no helmet, i.e. a safety violation) and `person`. The trained model is published on the **Hugging Face Hub**.

### Table of contents

- [Overview](#overview)
- [Results](#results)
- [Dataset](#dataset-1)
- [Training configuration](#training-configuration)
- [Class imbalance analysis](#class-imbalance-analysis)
- [Repository structure](#repository-structure)
- [Usage](#usage)
- [Tests](#tests)
- [Limitations](#limitations)
- [Possible improvements](#possible-improvements)
- [Resources](#resources)
- [Author](#author)
- [Contact](#contact)

### Overview

**Context.** Critical industrial environments, such as construction sites, mining and oil and gas facilities, require constant monitoring of correct PPE usage. Non-compliance, such as a worker without a helmet, is one of the leading causes of preventable accidents in these sectors.

**What was done**

- Curation and critical analysis of the public Hard Hat Workers dataset (7,035 images)
- Fine-tuning of a COCO-pretrained YOLOv8s for 50 epochs, with early stopping at epoch 32
- Per-class metric evaluation (precision, recall, mAP50 and mAP50-95)
- Identification of a class-imbalance limitation, with root-cause analysis
- Unit tests for the inference pipeline
- Model published on the Hugging Face Hub, for reproducibility

<p align="center">
  <img src="docs/images/pipeline_en.png" width="95%" alt="Project flow: dataset, exploratory analysis, fine-tuning, evaluation and publishing">
</p>

### Results

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| `head` | 0.932 | 0.931 | **0.965** | 0.670 |
| `helmet` | 0.962 | 0.952 | **0.985** | 0.678 |
| `person` | 1.000 | 0.000 | 0.038 | 0.021 |

<p align="center">
  <img src="docs/images/desempenho_classes_en.png" width="85%" alt="Per-class performance: precision, recall, mAP50 and mAP50-95 for helmet, head and person">
</p>

> **About the `person` class.** The dataset has strong class imbalance: only 450 `person` instances in training, versus 13,919 for `helmet` and 4,612 for `head`. This underrepresentation explains the poor performance on this class. Since the main goal is PPE compliance (helmet present or not), the relevant classes, `head` and `helmet`, reached mAP50 above 96%, which validates the approach.

**Training curves and normalized confusion matrix** (files from the model repository on Hugging Face):

<table align="center">
  <tr>
    <td align="center" width="50%"><img src="https://huggingface.co/marco1988/ppe-detection-yolov8/resolve/main/results.png" alt="YOLOv8s training curves"></td>
    <td align="center" width="50%"><img src="https://huggingface.co/marco1988/ppe-detection-yolov8/resolve/main/confusion_matrix_normalized.png" alt="Normalized confusion matrix"></td>
  </tr>
  <tr>
    <td align="center"><sub>Training curves</sub></td>
    <td align="center"><sub>Normalized confusion matrix</sub></td>
  </tr>
</table>

### Dataset

| Item | Detail |
|---|---|
| Name | Hard Hat Workers Computer Vision Model |
| Source | [Roboflow Universe](https://universe.roboflow.com), by Northeastern University, China |
| Version used | v10 (`raw_AllClasses`, no artificial augmentation) |
| Images | 7,035 (4,916 train, 1,413 validation and 706 test) |
| Classes | `head`, `helmet`, `person` |
| License | Public Domain |

<p align="center">
  <img src="docs/images/distribuicao_dados_en.png" width="95%" alt="Training instances per class and images per dataset split">
</p>

### Training configuration

| Parameter | Value |
|---|---|
| Architecture | YOLOv8s, COCO-pretrained |
| Epochs | 50 (early stopping at epoch 32) |
| Image size | 640×640 |
| Batch size | 16 |
| Optimizer | AdamW (auto) |
| Patience | 15 |
| Platform | Kaggle Notebooks (Tesla T4) |
| Training time | about 1h11min |

### Class imbalance analysis

Exploratory data analysis (EDA) showed significant class imbalance from the start, across the 18,981 instances of the training set:

- `helmet`: 13,919 bounding boxes (73.3%)
- `head`: 4,612 bounding boxes (24.3%)
- `person`: 450 bounding boxes (2.4%)

This distribution is expected in real-world workplace safety datasets: most photographed workers are compliant (wearing a helmet), and the `person` class plays a secondary, contextual role in the original dataset. The confusion matrix confirms that 100% of `person` instances were confused with the background. This indicates that the issue is **data representativeness**, not training configuration.

<p align="center">
  <img src="docs/images/exemplos_vs_map_en.png" width="70%" alt="Relationship between the number of training instances and mAP50 per class">
</p>

### Repository structure

```text
ppe-detection-yolov8-training/
├── README.md
├── requirements.txt
├── notebooks/
│   └── ppe-detection-yolov8-training.ipynb   # full training pipeline
├── src/
│   ├── __init__.py
│   ├── inference.py                          # standalone inference script
│   └── utils.py                              # drawing and helper functions
├── tests/
│   ├── __init__.py
│   └── test_inference.py                     # unit tests
└── docs/images/                              # figures and cards (PT/EN)
```

Weights and training artifacts live on Hugging Face (`marco1988/ppe-detection-yolov8`): `best.pt` (trained weights), `results.png` (training curves) and `confusion_matrix_normalized.png` (confusion matrix).

### Usage

```bash
pip install -r requirements.txt
```

```python
from src.inference import load_model, run_inference
from src.utils import draw_detections

model = load_model()
image, boxes, confs = run_inference(model, "path/to/image.jpg")
```

Or via command line:

```bash
python src/inference.py --image path/to/image.jpg --output result.jpg
```

### Tests

```bash
pytest tests/ -v
```

The tests cover the detection-drawing logic and safety-violation counting, **without requiring a GPU or a model download**. They therefore run fast in any environment, including CI/CD.

### Limitations

- The `person` class is not reliably detected (recall of 0.000 and mAP50 of 0.038) because it has only 450 training instances. The model should not be used to count or locate people.
- The focus is helmet compliance (`helmet` and `head`). Other PPE, such as vests, gloves and goggles, is out of scope.
- The dataset comes from a single source (Hard Hat Workers, Northeastern University, China). Performance in other environments, cameras and lighting conditions was not evaluated.
- The system is decision support and does not replace occupational safety supervision.

### Possible improvements

- Combine with a second dataset focused on person detection, to reinforce the `person` class
- Apply oversampling or class weighting to mitigate the imbalance
- Test larger architectures (YOLOv8m) if higher precision is needed
- Add CI/CD (GitHub Actions) to run the tests on every push
- Containerize the application with Docker to ease deployment

### Resources

| Resource | Link |
|---|---|
| Model weights (Hugging Face) | [marco1988/ppe-detection-yolov8](https://huggingface.co/marco1988/ppe-detection-yolov8) |
| Dataset (Roboflow) | Hard Hat Workers, Northeastern University, China |
| Notebook | `notebooks/ppe-detection-yolov8-training.ipynb` |
| Framework | [Ultralytics YOLOv8](https://docs.ultralytics.com/) |

### Author

Marco Aurélio Costa da Silva

### Contact

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=flat&logo=linkedin&logoColor=white)](https://linkedin.com/in/marco-costadasilva)
[![Email](https://img.shields.io/badge/Email-D14836?style=flat&logo=gmail&logoColor=white)](mailto:marco.dev.data@gmail.com)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat&logo=github&logoColor=white)](https://github.com/MarcoCostaSilva)
[![Lattes](https://img.shields.io/badge/Lattes-CNPq-blue?style=flat)](https://lattes.cnpq.br/8887305754672433)
[![Portfolio](https://img.shields.io/badge/Portfolio-050D1A?style=flat&logo=githubpages&logoColor=00C8FF)](https://marcocostasilva.github.io)

<p align="right"><a href="#english">↑ Back to top</a></p>
