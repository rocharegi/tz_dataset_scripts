import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import datetime
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras.callbacks import EarlyStopping
from collections import defaultdict
from sklearn.utils import shuffle

# Carregar o dataset HDF5
dataset_path = 'tz_soja.hdf5'

with h5py.File(dataset_path, "r") as f:
    images = np.array(f["images"])
    # class_names = np.array(f["class_names"])
    class_names = [label.decode("utf-8") for label in f["class_names"][:]]

from collections import Counter
import textwrap

# Conta as ocorrências por classe
class_counts = Counter(class_names)

# Ordena por nome de classe
sorted_items = sorted(class_counts.items())

# Número de pares de colunas (Classe & Qtde)
num_pairs = 6

# Agrupa os dados
rows = [
    sorted_items[i:i + num_pairs]
    for i in range(0, len(sorted_items), num_pairs)
]

# Construção da tabela LaTeX
latex_table = "\\begin{tabular}{" + " | ".join(["l r"] * num_pairs) + "}\n\\hline\n"
header = " & ".join(["Classe & Qtde"] * num_pairs) + " \\\\ \\hline\n"
latex_table += header

for row in rows:
    row_line = " & ".join([f"{cls} & {qty}" for cls, qty in row])
    latex_table += row_line + " \\\\\n"

latex_table += "\\hline\n\\end{tabular}"

# Exibir a tabela
print("\nTabela LaTeX com 6 pares de colunas:\n")
print(latex_table)

# # Dividir os dados em treinamento e teste
# x_train, x_test, y_train, y_test = train_test_split(
#     images, class_names, test_size=0.1, random_state=42
# )

# Número de amostras por classe no conjunto de teste
num_test_samples_per_class = 15

# Organizar imagens por classe
class_to_images = defaultdict(list)
for img, label in zip(images, class_names):
    class_to_images[label].append(img)

# Garantir que todas as classes têm amostras suficientes
for label, imgs in class_to_images.items():
    if len(imgs) < num_test_samples_per_class:
        raise ValueError(f"A classe '{label}' tem apenas {len(imgs)} imagens — insuficiente para {num_test_samples_per_class} testes.")

# Criar listas balanceadas de treino e teste
x_test, y_test = [], []
x_train, y_train = [], []

for label, imgs in class_to_images.items():
    imgs = shuffle(imgs, random_state=42)
    x_test.extend(imgs[:num_test_samples_per_class])
    y_test.extend([label] * num_test_samples_per_class)

    x_train.extend(imgs[num_test_samples_per_class:])
    y_train.extend([label] * (len(imgs) - num_test_samples_per_class))

# Converter para arrays numpy
x_train = np.array(x_train)
x_test = np.array(x_test)
y_train = np.array(y_train)
y_test = np.array(y_test)

# Normalizar os dados de entrada
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Mapear as classes para valores inteiros
class_to_int = {class_name: i for i, class_name in enumerate(np.unique(class_names))}

# Converter as classes em inteiros
y_train_int = np.array([class_to_int[class_name] for class_name in y_train])
y_test_int = np.array([class_to_int[class_name] for class_name in y_test])

# Converter as classes em one-hot encoding
num_classes = len(np.unique(class_names))
y_train = keras.utils.to_categorical(y_train_int, num_classes)
y_test = keras.utils.to_categorical(y_test_int, num_classes)

# Definir a arquitetura do modelo
# model = tf.keras.models.Sequential([
#         layers.Conv2D(16, kernel_size=(3, 3), activation="relu", input_shape=x_train.shape[1:]),
#         layers.Conv2D(32, kernel_size=(3, 3), activation="relu", padding="same"),
#         layers.Conv2D(64, kernel_size=(3, 3), activation="relu", padding="same"),
#         layers.MaxPooling2D(pool_size=(2, 2)),
#         layers.Flatten(),
#         layers.Dense(512, activation="relu"),
#         layers.BatchNormalization(),
#         layers.Dense(256, activation="relu"),
#         layers.Dropout(0.3),
#         layers.BatchNormalization(),
#         layers.Dense(128, activation="relu"),
#         layers.BatchNormalization(),
#         layers.Dense(num_classes, activation="softmax"),
# ])

# model.compile(
# 	loss=tf.keras.losses.CategoricalCrossentropy(from_logits=True),
# 	optimizer='adam',
#   metrics=['accuracy']
# )

# --- Configuração ---
ARQUIVO_LOG = "log_tempo_execucao.txt"

# 1. Início do registro de tempo
# Captura a hora e data atual para o início
hora_inicio = datetime.datetime.now()

import tensorflow as tf
from tensorflow.keras import layers, models

model = models.Sequential([
    # Bloco 1
    layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=x_train.shape[1:]),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Dropout(0.25),

    # Bloco 2
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Dropout(0.25),

    # Bloco 3
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Dropout(0.3),

    # Classificação
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation='softmax'),
])

# Compilando com otimizador ajustado
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Treinar o modelo
epochs = 100

early_stop = EarlyStopping(
    monitor='val_loss',       # ou 'val_accuracy', se preferir
    patience=3,               # número de épocas sem melhora antes de parar
    restore_best_weights=True
)
# history = model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=epochs)
history = model.fit(
    x_train, y_train,
    validation_data=(x_test, y_test),
    epochs=epochs,
    callbacks=[early_stop]  # aqui está o early stopping!
)

# Fazer previsões no conjunto de teste
y_pred = model.predict(x_test)

# Converter previsões one-hot encoding para rótulos de classe
y_pred_labels = np.argmax(y_pred, axis=1)
y_true_labels = np.argmax(y_test, axis=1)

# Converter rótulos de classe inteiros para nomes de classe
int_to_class = {v: k for k, v in class_to_int.items()}
y_pred_class_names = np.array([int_to_class[label] for label in y_pred_labels])

# 2. Fim do registro de tempo
# Captura a hora e data atual para o final
hora_fim = datetime.datetime.now()

# 3. Cálculo do tempo gasto
tempo_gasto = hora_fim - hora_inicio
# Formata o tempo gasto para uma string mais legível
tempo_gasto_formatado = str(tempo_gasto)

output_dir = '/content/drive/MyDrive/Colab Notebooks/results/'
exp_count = "10"
cpu_type = "GoogleCloud A100"

# Salvar apenas a arquitetura em JSON
model_json = model.to_json()
with open(output_dir + "cnn_model.json", "w") as json_file:
    json_file.write(model_json)

ARQUIVO_LOG = output_dir + "cnn_resultado_tempo_execucao_" + exp_count + ".txt"

# 4. Preparação do conteúdo para o arquivo
conteudo_log = f"""
--- Log de Execução ({cpu_type}) ---
Início: {hora_inicio.strftime('%Y-%m-%d %H:%M:%S.%f')}
Fim:    {hora_fim.strftime('%Y-%m-%d %H:%M:%S.%f')}
-----------------------
Tempo Gasto: {tempo_gasto_formatado}
"""

# 5. Gravação no arquivo
try:
    # 'a' abre o arquivo em modo append (anexa o novo log ao final, sem apagar o anterior)
    with open(ARQUIVO_LOG, "a") as arquivo:
        arquivo.write(conteudo_log)
        arquivo.write("\n" + "="*40 + "\n") # Separador para logs futuros

    print(f"\n--- Log gravado com sucesso no arquivo: {ARQUIVO_LOG} ---")
    print(f"Tempo total de execução: {tempo_gasto_formatado}")

except IOError as e:
    print(f"\nERRO ao tentar gravar no arquivo: {e}")

# Converter previsões e rótulos reais de one-hot encoding para índices inteiros
y_pred_labels = np.argmax(y_pred, axis=1)
y_true_labels = np.argmax(y_test, axis=1)

# Dicionário para converter de número para nome da classe
int_to_class = {v: k for k, v in class_to_int.items()}

# Obter os nomes das classes reais e preditas
y_pred_class_names = np.array([int_to_class[label] for label in y_pred_labels])
y_true_class_names = np.array([int_to_class[label] for label in y_true_labels])

# Empilhar lado a lado: Classe Real | Classe Predita
results = np.column_stack((y_true_class_names, y_pred_class_names))


# Salvar com cabeçalho
np.savetxt(output_dir + "cnn_resultado_classificacao_" + exp_count + ".txt", results, fmt="%s", delimiter="\t", header="Classe_Real\tClasse_Predita", comments='')

# Plotar o gráfico de acurácia
# plt.plot(history.history["accuracy"])
# plt.plot(history.history["val_accuracy"])
# plt.title("Convolutional Neural Network - CNN")
# plt.ylabel("Acurácia")
# plt.xlabel(str(epochs) + " épocas")
# plt.legend(["Treinamento", "Validação"], loc="upper left")
# plt.savefig("acuracia.png", dpi=300)
# plt.show()

# Supondo que você tenha algo como:
# history = model.fit(...)

import pandas as pd
import matplotlib.pyplot as plt


# Converte o histórico para DataFrame
hist_df = pd.DataFrame(history.history)

# Salva como CSV
hist_df.to_csv(output_dir + "cnn_historico_treinamento_" + exp_count + ".csv", index=False)
print("✅ Histórico de treinamento salvo como 'historico_treinamento.csv'.")

# --- Plota o gráfico de acurácia e perda ---
plt.figure(figsize=(10, 5))

# Acurácia
plt.subplot(1, 2, 1)
plt.plot(hist_df['accuracy'], label='Treinamento')
if 'val_accuracy' in hist_df:
    plt.plot(hist_df['val_accuracy'], label='Validação')
plt.title('Acurácia por Época')
plt.xlabel('Época')
plt.ylabel('Acurácia')
plt.legend()

# Perda
plt.subplot(1, 2, 2)
plt.plot(hist_df['loss'], label='Treinamento')
if 'val_loss' in hist_df:
    plt.plot(hist_df['val_loss'], label='Validação')
plt.title('Perda por Época')
plt.xlabel('Época')
plt.ylabel('Perda')
plt.legend()

plt.tight_layout()
plt.savefig(output_dir + "cnn_grafico_treinamento_" + exp_count + ".png", dpi=300)
plt.show()
print("✅ Gráfico de treinamento salvo como 'cnn_grafico_treinamento.png'.")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Lê o arquivo
arquivo = output_dir + "cnn_resultado_classificacao_" + exp_count + ".txt"
df = pd.read_csv(arquivo, sep=None, engine='python')

# Verifica as colunas obrigatórias
if not {'Classe_Real', 'Classe_Predita'}.issubset(df.columns):
    raise ValueError("O arquivo deve conter as colunas 'Classe_Real' e 'Classe_Predita'.")

# Extrai valores reais e preditos
y_true = df['Classe_Real']
y_pred = df['Classe_Predita']

# Lista todas as classes únicas
todas_as_classes = sorted(set(y_true.unique()).union(set(y_pred.unique())))

# Matriz de confusão
cm = confusion_matrix(y_true, y_pred, labels=todas_as_classes)

# Converte em DataFrame para salvar como CSV
cm_df = pd.DataFrame(cm, index=todas_as_classes, columns=todas_as_classes)
cm_df.to_csv(output_dir + "cnn_matriz_confusao_" + exp_count + ".csv", encoding='utf-8', sep=';')
print("✅ Matriz de confusão exportada como 'matriz_confusao.csv'.")

# --- Gera imagem compacta tipo 'heatmap pixelado' ---
plt.figure(figsize=(6, 5))  # imagem menor e mais simples
sns.heatmap(cm_df, cmap='viridis', cbar=True, square=True, xticklabels=False, yticklabels=False, annot=False)
plt.axis('off')  # remove eixos para parecer mais com uma imagem pura
plt.tight_layout()
plt.savefig(output_dir + "cnn_matriz_confusao_pixelada_" + exp_count + ".png", dpi=300)
plt.show()
plt.close()
print("✅ Imagem pixelada da matriz de confusão salva como 'matriz_confusao_pixelada.png'.")

# Salvar os pesos do modelo
# model.save_weights(output_dir + "cnn_model_" + exp_count + ".weights.h5")
# model.save(output_dir + "cnn_model_" + exp_count + ".weights.h5")
print("✅ Pesos do modelo salvos como 'cnn_model.weights.h5'.")

# Extrair características da camada antes da camada de saída
# Supondo que a última camada é a de saída e a penúltima é a camada de onde queremos extrair as características
feature_extractor = models.Model(
    inputs=model.inputs,
    outputs=model.layers[-2].output  # Pega a saída da penúltima camada (Dense(128, ...))
)

# Combine os dados de treinamento e teste para extrair características de todo o dataset
x_all = np.concatenate((x_train, x_test), axis=0)
y_all_int = np.concatenate((y_train_int, y_test_int), axis=0) # Usar os labels inteiros antes do one-hot

# Extrair características para todos os dados
extracted_features = feature_extractor.predict(x_all)

# Criar DataFrame com as características e classes
# Como não temos nomes de imagem, usaremos um identificador numérico simples.
# Se você tiver nomes de imagem disponíveis no futuro, pode substituí-los aqui.
# image_ids = [f"image_{i+1}" for i in range(len(x_all))] # Identificador numérico simples

# Converter labels inteiros de volta para nomes de classes para o DataFrame
int_to_class_all = {i: class_name for class_name, i in class_to_int.items()}
class_names_all = [int_to_class_all[label_int] for label_int in y_all_int]

# Criar um DataFrame
features_df = pd.DataFrame(extracted_features)
features_df['Classe'] = class_names_all

# Reordenar as colunas para ter a classe primeiro (opcional)
cols = features_df.columns.tolist()
cols = [cols[-1]] + cols[:-1] # Coloca a última coluna (Classe) no início
features_df = features_df[cols]

# Salvar as características extraídas em um arquivo CSV
features_df.to_csv(output_dir + "cnn_caracteristicas_extraidas_" + exp_count + ".csv", index=False)
print("✅ Características extraídas salvas como 'cnn_caracteristicas_extraidas.csv'.")