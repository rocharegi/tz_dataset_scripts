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

# Resize images before splitting into train/test
IMG_SIZE = 128 # You can adjust this if needed
#images = tf.image.resize(images, (IMG_SIZE, IMG_SIZE)).numpy() # Resize here

# Balancear dataset
num_test_samples_per_class = 10
class_to_images = defaultdict(list)
for img, label in zip(images, class_names):
    class_to_images[label].append(img)

for label, imgs in class_to_images.items():
    if len(imgs) < num_test_samples_per_class:
        raise ValueError(f"A classe '{label}' tem apenas {len(imgs)} imagens.")

x_test, y_test, x_train, y_train = [], [], [], []

for label, imgs in class_to_images.items():
    imgs = shuffle(imgs, random_state=42)
    x_test.extend(imgs[:num_test_samples_per_class])
    y_test.extend([label] * num_test_samples_per_class)
    x_train.extend(imgs[num_test_samples_per_class:])
    y_train.extend([label] * (len(imgs) - num_test_samples_per_class))

# Numpy e normalização
x_train = np.array(x_train).astype("float32") / 255.0
x_test = np.array(x_test).astype("float32") / 255.0
y_train = np.array(y_train)
y_test = np.array(y_test)

from tensorflow.keras.applications import VGG16


# Codificar classes
unique_classes = np.unique(class_names)
num_classes = len(unique_classes)
class_to_int = {class_name: i for i, class_name in enumerate(unique_classes)}
y_train_int = np.array([class_to_int[label] for label in y_train])
y_test_int = np.array([class_to_int[label] for label in y_test])
y_train = keras.utils.to_categorical(y_train_int, num_classes)
y_test = keras.utils.to_categorical(y_test_int, num_classes)

# 1. Início do registro de tempo
# Captura a hora e data atual para o início
hora_inicio = datetime.datetime.now()

# Simular AlexNet usando VGG16 como backbone pré-treinado
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))

# Congelar camadas convolucionais
for layer in base_model.layers:
    layer.trainable = False

# Adicionar camadas de classificação
model = keras.Sequential([
    base_model,
    layers.Flatten(),
    layers.Dense(4096, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(4096, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation='softmax')
])

# Compilar
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Early stopping
early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

# Treinar
history = model.fit(
    x_train, y_train,
    validation_data=(x_test, y_test),
    epochs=100,
    callbacks=[early_stop]
)

# Previsões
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

ARQUIVO_LOG = output_dir + "cnn_vgg16_tempo_execucao_" + exp_count + ".txt"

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
np.savetxt(output_dir + "cnn_vgg16_resultado_classificacao_" + exp_count + ".txt", results, fmt="%s", delimiter="\t", header="Classe_Real\tClasse_Predita", comments='')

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
hist_df.to_csv(output_dir + "cnn_vgg16_historico_treinamento_" + exp_count + ".csv", index=False)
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
plt.savefig(output_dir + "cnn_vgg16_grafico_treinamento_" + exp_count + ".png", dpi=300)
plt.show()
print("✅ Gráfico de treinamento salvo como 'grafico_treinamento.png'.")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Lê o arquivo
arquivo = output_dir + "cnn_vgg16_resultado_classificacao_" + exp_count + ".txt"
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
cm_df.to_csv(output_dir + "cnn_vgg16_matriz_confusao_" + exp_count + ".csv", encoding='utf-8', sep=';')
print("✅ Matriz de confusão exportada como 'matriz_confusao.csv'.")

# --- Gera imagem compacta tipo 'heatmap pixelado' ---
plt.figure(figsize=(6, 5))  # imagem menor e mais simples
sns.heatmap(cm_df, cmap='viridis', cbar=True, square=True, xticklabels=False, yticklabels=False, annot=False)
plt.axis('off')  # remove eixos para parecer mais com uma imagem pura
plt.tight_layout()
plt.savefig(output_dir + "cnn_vgg16_matriz_confusao_pixelada_" + exp_count + ".png", dpi=300)
plt.show()
plt.close()
print("✅ Imagem pixelada da matriz de confusão salva como 'matriz_confusao_pixelada.png'.")