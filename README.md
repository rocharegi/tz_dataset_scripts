# tz_dataset_scripts

Scripts para pré-processamento de imagens, treinamento, avaliação e extração de características em um conjunto de dados de sementes de soja submetidas ao teste de tetrazólio (TZ).

## Estrutura do Repositório

```text
tz_dataset_scripts/
├── 01_preprocessing/
│   └── 01_cut_images.py           # Recorte e alinhamento individual das sementes
├── 02_experiments/
│   ├── 01_cnn.py                  # CNN customizada (treinada do zero)
│   ├── 02_cnn_resnet50.py         # Transfer learning com ResNet50
│   ├── 03_cnn_vgg16.py            # Transfer learning com VGG16
│   ├── 04_efficientnet_B0-B7.py   # Fine-tuning com EfficientNet (B0–B7)
│   ├── 05_convnext.py             # Fine-tuning com ConvNeXtTiny (224x224)
│   ├── 06_vit.py                  # Vision Transformer (ViT) leve do zero
│   ├── 07_decision_tree.py        # Árvore de Decisão com descritores manuais
│   ├── 08_svm.py                  # SVM linear com descritores manuais e CV 5-fold
│   └── 09_mlp.py                  # MLP (Keras) com descritores manuais
└── LICENSE.txt
```

## Requisitos e Bibliotecas

- **Python 3.10+** (necessário devido à sintaxe de tipagem usada no pré-processamento).

### Instalação das dependências

Para utilizar **apenas o script de pré-processamento** (`01_preprocessing/`):

```bash
pip install numpy opencv-python
```

Para utilizar **todos os scripts** (pré-processamento e experimentos de Machine Learning / Deep Learning):

```bash
pip install numpy pandas h5py matplotlib seaborn scikit-learn scikit-image opencv-python tensorflow
```

| Biblioteca | Uso principal |
| :--- | :--- |
| `opencv-python` (`cv2`) | Segmentação do fundo azul, detecção de contornos, rotação das sementes e histograma de cores |
| `numpy` | Manipulação de arrays e pré-processamento numérico |
| `h5py` | Leitura dos arquivos de dataset no formato HDF5 (`.hdf5`) |
| `tensorflow` (Keras) | Modelos de Deep Learning (CNN, ResNet50, VGG16, EfficientNet, ConvNeXt, ViT e MLP) |
| `scikit-learn` | Divisão treino/teste, normalização (`StandardScaler`), SVM, Árvore de Decisão, validação cruzada e matriz de confusão |
| `scikit-image` (`skimage`) | Extração de descritores de textura e forma (GLCM, LBP e HOG) |
| `pandas` | Exportação de históricos, matrizes de confusão e características extraídas em CSV |
| `matplotlib` e `seaborn` | Geração de gráficos de treinamento, comparação de descritores e heatmaps da matriz de confusão |

## Descrição dos Scripts

### 1. Pré-processamento (`01_preprocessing/`)

- **`01_cut_images.py`**: Processa todas as imagens de um diretório de entrada (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`, `.webp`):
  1. Isola a região de fundo azul no espaço de cor HSV para descartar bordas externas.
  2. Detecta os contornos individuais de cada semente de soja.
  3. Recorta e rotaciona cada semente para alinhá-la na vertical (com orientação pelo centro de massa).
  4. Salva cada semente como `soja_<n>.jpg` em uma subpasta com o nome da imagem original, além das imagens de conferência `area_azul.jpg`, `preview_deteccoes.jpg` e `preview_area_azul_original.jpg`.

### 2. Experimentos (`02_experiments/`)

Todos os scripts de experimento leem um arquivo HDF5 contendo os datasets `images` (imagens RGB) e `class_names` (rótulos em UTF-8), realizam uma divisão balanceada de amostras por classe para teste e exportam os resultados da classificação (`.txt`), matriz de confusão (`.csv` e heatmap `.png`) e gráficos/métricas.

#### Deep Learning (classificação direta sobre imagens)

- **`01_cnn.py`**: CNN customizada com 3 blocos convolucionais (`Conv2D` + `BatchNormalization` + `MaxPooling2D` + `Dropout`) e camadas densas, com `EarlyStopping`. Também imprime uma tabela LaTeX com a distribuição de classes, salva a arquitetura em JSON e extrai características da penúltima camada para CSV.
- **`02_cnn_resnet50.py`**: Transfer learning com **ResNet50** pré-treinada na ImageNet (camadas base congeladas, entrada `128x128x3`) e topo com `GlobalAveragePooling2D` + camada densa.
- **`03_cnn_vgg16.py`**: Transfer learning com **VGG16** pré-treinada na ImageNet (camadas convolucionais congeladas, entrada `128x128x3`) e topo denso (`4096 -> 4096 -> num_classes`).
- **`04_efficientnet_B0-B7.py`**: Fine-tuning com **EfficientNetB0** pré-treinada na ImageNet (adaptável para outras variantes B0–B7 do Keras), com conversão automática de grayscale para RGB e extração de características da camada de pooling global.
- **`05_convnext.py`**: Fine-tuning com **ConvNeXtTiny** pré-treinada na ImageNet (entrada `224x224x3`, usando `tz_soja_224.hdf5`), salvando pesos (`.weights.h5`) e características extraídas em CSV.
- **`06_vit.py`**: **Vision Transformer (ViT)** leve treinado do zero (imagens `128x128`, patches `16x16`, 8 camadas Transformer e 4 cabeças de atenção), salvando pesos (`.weights.h5`) e características extraídas da base completa em CSV.

#### Aprendizado Clássico e MLP com Descritores Manuais

Os scripts abaixo extraem descritores de **Cor** (Histograma RGB), **Textura** (GLCM e LBP) e **Forma** (HOG), normalizam os atributos com `StandardScaler` e avaliam os classificadores:

- **`07_decision_tree.py`**: Classificação com Árvore de Decisão (`DecisionTreeClassifier`).
- **`08_svm.py`**: Classificação com SVM linear (`SVC(kernel="linear")`) e validação cruzada 5-fold (`cross_val_score`) em múltiplas rodadas.
- **`09_mlp.py`**: Classificação com rede Perceptron Multicamadas (MLP em Keras: camadas densas `256 -> 128 -> num_classes` com `Dropout(0.3)`).

## Como Rodar

### 1. Recortar sementes de um diretório de imagens

Informe o diretório de origem das imagens e o diretório de destino como argumentos na linha de comando:

```bash
python 01_preprocessing/01_cut_images.py <diretorio_origem> <diretorio_destino>
```

**Exemplo:**

```bash
python 01_preprocessing/01_cut_images.py ./dados/imagens_originais ./dados/sementes_recortadas
```

### 2. Executar os scripts de experimento

#### Preparação do ambiente (execução local vs. Google Colab)

Os scripts em `02_experiments/` foram originalmente desenvolvidos para execução no **Google Colab** com Google Drive montado. Antes de executá-los localmente:

1. **Dataset HDF5**: Certifique-se de que o arquivo `tz_soja.hdf5` (ou `tz_soja_224.hdf5` no caso de `05_convnext.py`) esteja no caminho definido na variável `dataset_path` / `file_path` do script.
2. **Diretório de saída**: Ajuste a variável `output_dir` (ou `exp_title` em `05_convnext.py`) para uma pasta local existente (por padrão, aponta para `/content/drive/MyDrive/Colab Notebooks/results/` ou `.../resultados/`).
3. **Importação do Google Colab**: Nos scripts `04_efficientnet_B0-B7.py`, `05_convnext.py` e `06_vit.py`, remova ou comente as linhas com `from google.colab import drive` e `drive.mount(...)` se estiver rodando fora do Colab.
4. **Seleção de descritores (opcional)**: Nos scripts `07_decision_tree.py`, `08_svm.py` e `09_mlp.py`, você pode descomentar/comentar as entradas do dicionário `experiments` para escolher quais descritores (`Cor`, `GLCM`, `LBP`, `HOG` ou `Combinação de Todas`) deseja executar.

#### Exemplos de execução

```bash
# Treinar e avaliar a CNN customizada
python 02_experiments/01_cnn.py

# Treinar e avaliar com ResNet50
python 02_experiments/02_cnn_resnet50.py

# Treinar e avaliar com VGG16
python 02_experiments/03_cnn_vgg16.py

# Treinar e avaliar com EfficientNetB0
python 02_experiments/04_efficientnet_B0-B7.py

# Treinar e avaliar com ConvNeXtTiny (dataset 224x224)
python 02_experiments/05_convnext.py

# Treinar e avaliar com Vision Transformer (ViT)
python 02_experiments/06_vit.py

# Experimentos com descritores manuais
python 02_experiments/07_decision_tree.py
python 02_experiments/08_svm.py
python 02_experiments/09_mlp.py
```

### Saídas geradas pelos experimentos

Conforme configurado em cada script, os arquivos gerados no diretório de saída incluem:

- `*_resultado_classificacao_*.txt`: pares `Classe_Real` e `Classe_Predita` no conjunto de teste.
- `*_matriz_confusao_*.csv` e `*_matriz_confusao_pixelada_*.png`: matriz de confusão em CSV e visualização em heatmap.
- `*_historico_treinamento_*.csv` e `*_grafico_treinamento_*.png`: evolução de acurácia e perda por época (modelos de Deep Learning).
- `*_tempo_execucao_*.txt`: registro de início, fim e duração total do experimento.
- `*_caracteristicas_extraidas*.csv` e `*.weights.h5`: vetores de características extraídos e pesos salvos (quando habilitados no script).

## Licença

Consulte o arquivo [LICENSE.txt](LICENSE.txt) para detalhes sobre a licença (CC BY-NC-ND 4.0).
