🦺 PPE Detection with YOLOv8
Detecção de Equipamentos de Proteção Individual com YOLOv8

🌐 Language / Idioma
🇧🇷 Português → seções marcadas com [PT]
🇺🇸 English → sections marked with [EN]

---

🇧🇷 [PT] Visão Geral do Projeto

Este repositório documenta o desenvolvimento de um sistema de detecção automatizada de Equipamentos de Proteção Individual (EPI) com Inteligência Artificial, focado em identificar conformidade de uso de capacete em ambientes industriais.

Contexto

Ambientes industriais críticos - como canteiros de obra, mineração e instalações de óleo & gás - exigem monitoramento constante do uso correto de EPIs. A não conformidade (trabalhador sem capacete) é uma das principais causas de acidentes evitáveis nesses setores.

A solução proposta utiliza um modelo de visão computacional baseado na arquitetura YOLOv8, fine-tuned para detectar três classes: `helmet` (capacete), `head` (cabeça sem capacete - violação de segurança) e `person` (pessoa).

O que foi feito

- Curadoria e análise crítica do dataset (7.035 imagens, dataset público Hard Hat Workers)
- Fine-tuning de um modelo YOLOv8s pré-treinado (COCO) por 50 épocas (parada antecipada na época 32)
- Avaliação rigorosa de métricas por classe (Precision, Recall, mAP50, mAP50-95)
- Identificação de limitação por desbalanceamento de classes e análise de causa raiz
- Testes unitários para o pipeline de inferência
- Modelo publicado no Hugging Face Hub para reprodutibilidade

🇺🇸 [EN] Project Overview

This repository documents the development of an automated Personal Protective Equipment (PPE) detection system powered by Artificial Intelligence, focused on identifying helmet-wearing compliance in industrial environments.

Context

Critical industrial environments - such as construction sites, mining, and oil & gas facilities - require constant monitoring of correct PPE usage. Non-compliance (a worker without a helmet) is one of the leading causes of preventable accidents in these sectors.

The proposed solution uses a computer vision model based on the YOLOv8 architecture, fine-tuned to detect three classes: `helmet`, `head` (no helmet - safety violation), and `person`.

What was done

- Curation and critical analysis of the dataset (7,035 images, public Hard Hat Workers dataset)
- Fine-tuning of a pretrained YOLOv8s model (COCO) for 50 epochs (early stopping at epoch 32)
- Rigorous per-class metric evaluation (Precision, Recall, mAP50, mAP50-95)
- Root-cause analysis of a class-imbalance limitation
- Unit tests for the inference pipeline
- Model published to Hugging Face Hub for reproducibility

---

📊 Results at a Glance / Resultados em Resumo

| Class / Classe | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| **head** | 0.932 | 0.931 | **0.965** | 0.670 |
| **helmet** | 0.962 | 0.952 | **0.985** | 0.678 |
| **person** | 1.000 | 0.000 | 0.038 | 0.021 |

🇧🇷 [PT] **Nota sobre a classe `person`:** o dataset possui forte desbalanceamento - apenas 450 instâncias de `person` no treino, contra 13.919 de `helmet` e 4.612 de `head`. Essa sub-representação severa explica o desempenho insuficiente nessa classe. Como o objetivo principal do projeto é avaliar conformidade de uso de EPI (capacete sim/não), as classes relevantes - `head` e `helmet` - atingiram mAP50 acima de 96%, validando a abordagem.

🇺🇸 [EN] **Note on the `person` class:** the dataset has strong class imbalance - only 450 `person` instances in training, versus 13,919 for `helmet` and 4,612 for `head`. This severe underrepresentation explains the poor performance on this class. Since the project's primary goal is PPE compliance (helmet present or not), the relevant classes - `head` and `helmet` - achieved mAP50 above 96%, validating the approach.

---

🗂️ Repository Structure / Estrutura do Repositório

```
ppe-detection-yolov8-training/
│
├── README.md
├── requirements.txt
│
├── notebooks/
│   └── ppe-detection-yolov8-training.ipynb   ← full training pipeline / pipeline completo de treino
│
├── src/
│   ├── __init__.py
│   ├── inference.py       ← standalone inference script / script de inferência standalone
│   └── utils.py           ← drawing & helper functions / funções auxiliares e de desenho
│
├── tests/
│   ├── __init__.py
│   └── test_inference.py  ← unit tests / testes unitários
│
└── 🤗 Hugging Face: marco1988/ppe-detection-yolov8
    ├── best.pt                          ← trained model weights / pesos do modelo treinado
    ├── results.png                      ← training curves / curvas de treino
    └── confusion_matrix_normalized.png  ← confusion matrix / matriz de confusão
```

---

📦 Dataset

🇧🇷 [PT] Detalhes do Dataset

- **Nome:** Hard Hat Workers Computer Vision Model
- **Fonte:** [Roboflow Universe](https://universe.roboflow.com) - by Northeastern University - China
- **Versão usada:** v10 (`raw_AllClasses`, sem augmentation artificial)
- **Total de imagens:** 7.035 (4.916 treino / 1.413 validação / 706 teste)
- **Classes:** `head`, `helmet`, `person`
- **Licença:** Public Domain

🇺🇸 [EN] Dataset Details

- **Name:** Hard Hat Workers Computer Vision Model
- **Source:** [Roboflow Universe](https://universe.roboflow.com) - by Northeastern University - China
- **Version used:** v10 (`raw_AllClasses`, no artificial augmentation)
- **Total images:** 7,035 (4,916 train / 1,413 valid / 706 test)
- **Classes:** `head`, `helmet`, `person`
- **License:** Public Domain

---

🏋️ Training Configuration / Configuração de Treino

| Parameter / Parâmetro | Value / Valor |
|---|---|
| Architecture / Arquitetura | YOLOv8s |
| Epochs / Épocas | 50 (early stopping at 32 / parada antecipada em 32) |
| Image size / Tamanho de imagem | 640×640 |
| Batch size | 16 |
| Optimizer / Otimizador | AdamW (auto) |
| Patience | 15 |
| Platform / Plataforma | Kaggle Notebooks (Tesla T4) |
| Training time / Tempo de treino | ~1h11min |

---

🚀 Quick Start / Início Rápido

🇧🇷 [PT] Usando o modelo treinado

```bash
pip install -r requirements.txt
```

```python
from src.inference import load_model, run_inference
from src.utils import draw_detections

model = load_model()
image, boxes, confs = run_inference(model, "caminho/para/imagem.jpg")
```

Ou via linha de comando:

```bash
python src/inference.py --image caminho/para/imagem.jpg --output resultado.jpg
```

🇺🇸 [EN] Using the trained model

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

---

🧪 Running Tests / Rodando os Testes

```bash
pytest tests/ -v
```

🇧🇷 [PT] Os testes cobrem a lógica de desenho de detecções e contagem de violações de segurança, sem depender de GPU ou download do modelo - rodam rápido em qualquer ambiente, inclusive CI/CD.

🇺🇸 [EN] Tests cover the detection-drawing logic and safety-violation counting, without requiring GPU or model download - they run fast in any environment, including CI/CD.

---

🔬 Key Analysis / Análises Principais

🇧🇷 [PT] Desbalanceamento de Classes

A análise exploratória (EDA) revelou desbalanceamento significativo entre as classes desde o início:

- `helmet`: 13.919 bounding boxes (75%)
- `head`: 4.612 bounding boxes (25%)
- `person`: 450 bounding boxes (2,4%)

Essa distribuição é esperada em datasets reais de segurança do trabalho - a maioria dos trabalhadores fotografados está em conformidade (usando capacete), e a classe `person` tem papel secundário/contextual no dataset original. A matriz de confusão confirma que 100% das instâncias de `person` foram confundidas com background, validando que o problema é de representatividade dos dados, não de configuração do treino.

🇺🇸 [EN] Class Imbalance

Exploratory Data Analysis (EDA) revealed significant class imbalance from the start:

- `helmet`: 13,919 bounding boxes (75%)
- `head`: 4,612 bounding boxes (25%)
- `person`: 450 bounding boxes (2.4%)

This distribution is expected in real-world workplace safety datasets - most photographed workers are compliant (wearing a helmet), and the `person` class plays a secondary/contextual role in the original dataset. The confusion matrix confirms that 100% of `person` instances were confused with background, validating that the issue lies in data representativeness, not training configuration.

---

🗺️ Possible Improvements / Possíveis Melhorias

🇧🇷 [PT]
- Combinar com um segundo dataset focado em detecção de pessoas para reforçar a classe `person`
- Aplicar oversampling ou class weighting para mitigar o desbalanceamento
- Testar arquiteturas maiores (YOLOv8m) caso seja necessário maior precisão
- Adicionar pipeline de CI/CD (GitHub Actions) para rodar os testes automaticamente a cada push
- Containerizar a aplicação com Docker para facilitar deploy

🇺🇸 [EN]
- Combine with a second dataset focused on person detection to reinforce the `person` class
- Apply oversampling or class weighting to mitigate the imbalance
- Test larger architectures (YOLOv8m) if higher precision is needed
- Add a CI/CD pipeline (GitHub Actions) to automatically run tests on every push
- Containerize the application with Docker to ease deployment

---

📎 Resources / Recursos

| Resource / Recurso | Link |
|---|---|
| 🤗 Model weights (Hugging Face) | [marco1988/ppe-detection-yolov8](https://huggingface.co/marco1988/ppe-detection-yolov8) |
| 📦 Dataset (Roboflow) | Hard Hat Workers - Northeastern University - China |
| 📓 Notebook | `notebooks/ppe-detection-yolov8-training.ipynb` |
| 🏗️ Framework | Ultralytics YOLOv8 |

---

👤 Author / Autor

Marco Aurélio Costa da Silva
