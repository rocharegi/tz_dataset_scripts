import h5py
import numpy as np
import tensorflow as tf
from sklearn.utils import shuffle
from collections import defaultdict
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, Model, Input
from google.colab import drive

# Carregar o dataset HDF5
dataset_path = 'tz_soja.hdf5'

with h5py.File(dataset_path, "r") as f:
    images = np.array(f["images"])
    # class_names = np.array(f["class_names"])
    class_names = [label.decode("utf-8") for label in f["class_names"][:]]

# Separar imagens por classe
num_test_samples_per_class = 10
class_to_images = defaultdict(list)
for img, label in zip(images, class_names):
    class_to_images[label].append(img)

# Verificar se há imagens suficientes por classe
for label, imgs in class_to_images.items():
    if len(imgs) < num_test_samples_per_class:
        raise ValueError(f"A classe '{label}' tem apenas {len(imgs)} imagens.")

# Dividir treino/teste balanceado
x_test, y_test, x_train, y_train = [], [], [], []
for label, imgs in class_to_images.items():
    imgs = shuffle(imgs, random_state=42)
    x_test.extend(imgs[:num_test_samples_per_class])
    y_test.extend([label] * num_test_samples_per_class)
    x_train.extend(imgs[num_test_samples_per_class:])
    y_train.extend([label] * (len(imgs) - num_test_samples_per_class))

x_train = np.array(x_train).astype("float32") / 255.0
x_test = np.array(x_test).astype("float32") / 255.0
y_train = np.array(y_train)
y_test = np.array(y_test)

# Mapear rótulos para inteiros
unique_classes = np.unique(class_names)
class_to_int = {name: i for i, name in enumerate(unique_classes)}
y_train_int = np.array([class_to_int[name] for name in y_train])
y_test_int = np.array([class_to_int[name] for name in y_test])
num_classes = len(unique_classes)

# One-hot encoding
y_train = to_categorical(y_train_int, num_classes)
y_test = to_categorical(y_test_int, num_classes)

# Verificar e adaptar canais da imagem (caso grayscale)
if x_train.shape[-1] == 1:
    x_train = tf.image.grayscale_to_rgb(x_train)
    x_test = tf.image.grayscale_to_rgb(x_test)

# Construir modelo com EfficientNetB0
input_shape = x_train.shape[1:]
base_model = EfficientNetB0(include_top=False, weights='imagenet', input_shape=input_shape)
base_model.trainable = True  # Congelar camadas base

inputs = Input(shape=input_shape)
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation='softmax')(x)

model = Model(inputs, outputs)

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),  # learning rate menor
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Treinar o modelo
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history = model.fit(
    x_train, y_train,
    validation_data=(x_test, y_test),
    epochs=50,
    callbacks=[early_stop],
    batch_size=32
)

# Avaliação e predição
y_pred = model.predict(x_test)
y_pred_labels = np.argmax(y_pred, axis=1)
y_true_labels = np.argmax(y_test, axis=1)

exp_count = "10"
exp_title = "EfficientNetB0_"
output_dir = '/content/drive/MyDrive/Colab Notebooks/results/'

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
np.savetxt(output_dir + exp_title + "resultado_classificacao_" + exp_count + ".txt", results, fmt="%s", delimiter="\t", header="Classe_Real\tClasse_Predita", comments='')

import pandas as pd
import matplotlib.pyplot as plt

# Converte o histórico para DataFrame
hist_df = pd.DataFrame(history.history)

# Salva como CSV
hist_df.to_csv(output_dir + exp_title + "historico_treinamento_" + exp_count + ".csv", index=False)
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
plt.savefig(output_dir + exp_title + "grafico_treinamento_" + exp_count + ".png", dpi=300)
plt.show()
print("✅ Gráfico de treinamento salvo como 'grafico_treinamento.png'.")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os

# Lê o arquivo
arquivo = output_dir + exp_title + "resultado_classificacao_" + exp_count + ".txt"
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
cm_df.to_csv(output_dir + exp_title + "matriz_confusao_" + exp_count + ".csv", encoding='utf-8', sep=';')
print("✅ Matriz de confusão exportada como '{}'".format(output_dir + exp_title + "matriz_confusao.csv"))

# --- Gera imagem compacta tipo 'heatmap pixelado' ---
plt.figure(figsize=(6, 5))  # imagem menor e mais simples
sns.heatmap(cm_df, cmap='viridis', cbar=True, square=True, xticklabels=False, yticklabels=False, annot=False)
plt.axis('off')  # remove eixos para parecer mais com uma imagem pura
plt.tight_layout()
plt.savefig(output_dir + exp_title + "matriz_confusao_pixelada_" + exp_count + ".png", dpi=300)
plt.show()
plt.close()
print("✅ Imagem pixelada da matriz de confusão salva como '{}'".format(output_dir + exp_title + "matriz_confusao_pixelada.png"))

import pandas as pd
import numpy as np
import os

# Salvar pesos do modelo treinado
# model.save_weights(output_dir + exp_title + 'pesos_modelo.weights.h5')
# print("✅ Pesos do modelo salvos como '{}'".format(output_dir + exp_title + 'pesos_modelo.weights.h5'))

# --- Extrair características da camada convolucional da base inteira ---

# Crie um modelo que termina na camada de pooling global antes da camada densa
feature_extractor = Model(inputs=model.inputs, outputs=model.get_layer('global_average_pooling2d').output)

# Combine os dados de treino e teste para extrair características da base inteira
# É importante usar os dados originais antes da normalização, se necessário,
# ou garantir que a normalização seja aplicada consistentemente.
# Neste caso, o modelo espera dados normalizados [0, 1], então usamos os dados normalizados.
all_images = np.concatenate((x_train, x_test), axis=0)
all_labels_int = np.concatenate((y_train_int, y_test_int), axis=0)

# Obtenha as características para todos os dados
features_all = feature_extractor.predict(all_images)

# Obter os nomes das classes reais para todos os dados
all_class_names = np.array([int_to_class[label] for label in all_labels_int])

# Criar DataFrame com características e classes
features_all_df = pd.DataFrame(features_all)
features_all_df['Classe_Real'] = all_class_names

# Como não temos nomes de arquivos no HDF5, vamos criar um identificador simples para cada imagem
# baseado na sua posição original no dataset combinado (treino + teste)
features_all_df['ID_Imagem'] = [f'imagem_{i}' for i in range(len(features_all_df))]

# Reorganizar colunas para ter ID e Classe no início
cols = ['ID_Imagem', 'Classe_Real'] + [col for col in features_all_df.columns if col not in ['ID_Imagem', 'Classe_Real']]
features_all_df = features_all_df[cols]


# Salvar as características extraídas com classes e IDs
# features_all_df.to_csv(output_dir + exp_title + "caracteristicas_extraidas_base_completa_" + exp_count + ".csv", index=False)
# print("✅ Características extraídas da camada convolucional da base completa salvas como '{}'".format(output_dir + exp_title + "caracteristicas_extraidas_base_completa.csv"))