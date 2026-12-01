import h5py
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from skimage.feature import graycomatrix, graycoprops, local_binary_pattern, hog
from skimage.color import rgb2gray
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix
from collections import defaultdict

# Função para extrair histograma de cores
def extract_color_histogram(image, bins=(8, 8, 8)):
    hist = cv2.calcHist([image], [0, 1, 2], None, bins, [0, 256, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()

# Função para extrair características de textura usando GLCM
def extract_glcm_features(image):
    gray = rgb2gray(image)
    gray = (gray * 255).astype(np.uint8)
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    return np.array([contrast, energy, homogeneity])

# Função para extrair textura usando LBP
def extract_lbp(image):
    gray = rgb2gray(image)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)
    return hist

# Função para extrair características de forma usando HOG
def extract_hog(image):
    gray = rgb2gray(image)
    features = hog(gray, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True)
    return features

# Carregar o dataset HDF5
file_path = 'tz_soja.hdf5'

# Carregando o dataset
with h5py.File(file_path, "r") as f:
    images = np.array(f["images"])
    # labels_raw = np.array(label.decode("utf-8") for label in f["class_names"][:])
    labels_raw = np.array([label.decode("utf-8") for label in f["class_names"][:]])

# Pré-processamento dos rótulos
class_names, labels = np.unique(labels_raw, return_inverse=True)

exp_count = 10
exp_title = "Descritores_SVM_"
output_dir = '/content/drive/MyDrive/Colab Notebooks/resultados/'

for count in range(1,exp_count):
  # Selecionar 10 imagens de cada classe para teste
  test_indices = []
  class_to_indices = defaultdict(list)

  for idx, label in enumerate(labels):
      class_to_indices[label].append(idx)

  np.random.seed(42 + count)
  for label, indices in class_to_indices.items():
      selected = np.random.choice(indices, size=15, replace=False)
      test_indices.extend(selected)

  test_indices = np.array(test_indices)
  train_indices = np.setdiff1d(np.arange(len(labels)), test_indices)

  X_test_imgs = images[test_indices]
  y_test = labels[test_indices]
  X_train_imgs = images[train_indices]
  y_train = labels[train_indices]

  # Extração de características
  print("Extraindo características...")
  X_color = np.array([extract_color_histogram(img) for img in images])
  X_glcm = np.array([extract_glcm_features(img) for img in images])
  X_lbp = np.array([extract_lbp(img) for img in images])
  X_hog = np.array([extract_hog(img) for img in images])

  X_combined = np.hstack([X_color, X_glcm, X_lbp, X_hog])

  experiments = {
      # "Cor (Histograma)": X_color,
      # "Textura (GLCM)": X_glcm,
      # "Textura (LBP)": X_lbp,
      "Forma (HOG)": X_hog
      # "Combinação de Todas": X_combined
  }

  res = []

  exp_count = str(count)
  print("\n==========================================")
  print(f"\n[ Experimento: {exp_title}{exp_count} ]")
  print("\n==========================================")
  for name, X in experiments.items():
      print(f"\n[ Experimento: {name} ]")

      X_train = X[train_indices]
      X_test = X[test_indices]

      model = make_pipeline(StandardScaler(), SVC(kernel="linear"))

      scores = cross_val_score(model, X_train, y_train, cv=5)
      print(f"Acurácia Média (validação cruzada): {scores.mean():.4f} (+/- {scores.std():.4f})")

      model.fit(X_train, y_train)

      test_accuracy = model.score(X_test, y_test)
      print(f"Acurácia no conjunto de teste: {test_accuracy:.4f}")

      y_pred = model.predict(X_test)
      # print("\nRelatório de Classificação:")
      # print(classification_report(y_test, y_pred, target_names=class_names))

      y_pred_class_names = np.array([class_names[pred] for pred in y_pred])
      y_true_class_names = np.array([class_names[true] for true in y_test])

      results = np.column_stack((y_true_class_names, y_pred_class_names))

      np.savetxt(f"{output_dir}{exp_title}_resultado_classificacao_{exp_count}_{name.replace(' ', '_')}.txt", results, fmt="%s", delimiter="\t", header="Classe_Real\tClasse_Predita", comments='')

      arquivo = f"{output_dir}{exp_title}_resultado_classificacao_{exp_count}_{name.replace(' ', '_')}.txt"
      df = pd.read_csv(arquivo, sep='\t', engine='python')

      if not {'Classe_Real', 'Classe_Predita'}.issubset(df.columns):
          raise ValueError("O arquivo deve conter as colunas 'Classe_Real' e 'Classe_Predita'.")

      y_true = df['Classe_Real']
      y_pred = df['Classe_Predita']
      todas_as_classes = sorted(set(y_true.unique()).union(set(y_pred.unique())))

      cm = confusion_matrix(y_true, y_pred, labels=todas_as_classes)

      cm_df = pd.DataFrame(cm, index=todas_as_classes, columns=todas_as_classes)
      cm_df.to_csv(f"{output_dir}{exp_title}_{name.replace(' ', '_')}_matriz_confusao_{exp_count}.csv", encoding='utf-8', sep=';')
      print(f"✅ Matriz de confusão exportada como '{exp_title}_{name.replace(' ', '_')}_matriz_confusao_{exp_count}.csv'.")

      plt.figure(figsize=(6, 5))
      sns.heatmap(cm_df, cmap='viridis', cbar=True, square=True, xticklabels=False, yticklabels=False, annot=False)
      plt.axis('off')
      plt.tight_layout()
      plt.savefig(f"{output_dir}{exp_title}_{name.replace(' ', '_')}_matriz_confusao_pixelada_{exp_count}.png", dpi=300)
      plt.show()
      plt.close()
      print(f"✅ Imagem pixelada da matriz de confusão salva como '{exp_title}_{name.replace(' ', '_')}_matriz_confusao_pixelada_{exp_count}.png'.")

      res.append({
          "Experimento": name,
          "Acurácia Média (CV)": scores.mean(),
          "Desvio": scores.std(),
          "Acurácia Teste": test_accuracy
      })

  df_res = pd.DataFrame(res)
  df_res.to_csv(f"{output_dir}{exp_title}_resultados_classificacao_soja_{exp_count}.csv", index=False)

  plt.figure(figsize=(8, 5))
  sns.barplot(x="Experimento", y="Acurácia Média (CV)", data=df_res)
  plt.xticks(rotation=45)
  plt.ylabel("Acurácia Média")
  plt.title("Comparação dos Descritores")
  plt.tight_layout()
  plt.show()