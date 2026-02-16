library(cluster)
library(scales)

# ================================
# CARICAMENTO DATI
# ================================
setwd("C:/Users/miche/Desktop/Progetto SAD/SAD-Project-Analysis-of-the-NDB-UFES-Oral-Cancer-and-Leukoplakia-Dataset/R/RQ/RQ1")
PROJECT_ROOT <- normalizePath("../../../../", winslash = "/")
DATA <- file.path(PROJECT_ROOT, "dataset")
DATASET_ORIGINALE <- file.path(DATA, "dataset_modificato.csv")

df <- read.csv(DATASET_ORIGINALE, header = TRUE, sep = ";")

# ================================
# SELEZIONE VARIABILI MORFOLOGICHE (NUMERICHE)
# ================================

colonne_clustering <- c("larger_size", "numero_nuclei")
df_clustering <- df[, colonne_clustering]

df_clustering$larger_size   <- as.numeric(df_clustering$larger_size)
df_clustering$numero_nuclei <- as.numeric(df_clustering$numero_nuclei)

# ================================
# RIMOZIONE NA (COERENTE)
# ================================

complete_idx <- complete.cases(df_clustering)
df_clustering <- df_clustering[complete_idx, ]
df_complete   <- df[complete_idx, ]

# ================================
# STANDARDIZZAZIONE (FONDAMENTALE)
# ================================

X <- scale(df_clustering)

# ================================
# MATRICE DI DISTANZA EUCLIDEA
# ================================

dist_euclid <- dist(X, method = "euclidean")

# ================================
# CLUSTERING GERARCHICO (COMPLETE LINKAGE)
# ================================

hc <- hclust(dist_euclid, method = "median")

# ================================
# DENDROGRAMMA
# ================================

plot(
  hc,
  labels = FALSE,
  hang = -1,
  main = "Clustering gerarchico (Metodo della mediana, distanza euclidea)",
  xlab = "Osservazioni",
  ylab = "Distanza euclidea"
)

# ================================
# SCELTA NUMERO DI CLUSTER (SILHOUETTE)
# ================================

silhouette_analysis <- function(k){
  clusters <- cutree(hc, k = k)
  sil <- silhouette(clusters, dist_euclid)
  mean(sil[, 3])
}

k_values <- 2:10
silhouette_scores <- sapply(k_values, silhouette_analysis)

plot(
  k_values,
  silhouette_scores,
  type = "b",
  pch = 19,
  xlab = "Numero di cluster",
  ylab = "Silhouette media",
  main = "Metodo della silhouette"
)

optimal_k <- k_values[which.max(silhouette_scores)]
cat("Numero ottimale di cluster:", optimal_k, "\n")

# ================================
# CLUSTERING FINALE
# ================================

df_complete$cluster <- factor(cutree(hc, k = optimal_k))

# ================================
# CONTINGENZA CLUSTER × DIAGNOSI
# ================================

tab_cluster_diagnosi <- table(df_complete$cluster, df_complete$diagnosis)
print(tab_cluster_diagnosi)

prop.table(tab_cluster_diagnosi, margin = 1) * 100
prop.table(tab_cluster_diagnosi, margin = 2) * 100

# ================================
# CENTROIDI (EUCLIDEI, COERENTI)
# ================================

centroids <- aggregate(
  cbind(larger_size, numero_nuclei) ~ cluster,
  data = df_complete,
  mean
)

# ================================
# GRAFICO FINALE
# ================================

plot(
  df_complete$larger_size,
  df_complete$numero_nuclei,
  col = df_complete$cluster,
  pch = 19,
  xlab = "Dimensione della lesione (cm)",
  ylab = "Numero di nuclei",
  main = "Fenotipi morfologici (Clustering gerarchico)"
)

points(
  centroids$larger_size,
  centroids$numero_nuclei,
  pch = 4,
  cex = 2,
  lwd = 3
)

legend(
  "topright",
  legend = c(paste("Cluster", levels(df_complete$cluster)), "Centroide"),
  col = c(1:length(levels(df_complete$cluster)), "black"),
  pch = c(rep(19, length(levels(df_complete$cluster))), 4)
)

# ================================
# WCSS / BCSS / CALINSKI–HARABASZ (EUCLIDEI)
# ================================

clusters <- as.integer(df_complete$cluster)
k <- length(unique(clusters))
n <- nrow(X)

# centroide globale
global_centroid <- colMeans(X)

# centroidi per cluster
centroids_euclid <- aggregate(X, by = list(cluster = clusters), FUN = mean)
centroids_mat <- as.matrix(centroids_euclid[, -1])

# WCSS
wcss <- 0
for (i in 1:k) {
  idx <- which(clusters == i)
  Xi <- X[idx, , drop = FALSE]
  ci <- centroids_mat[i, ]
  wcss <- wcss + sum(rowSums((Xi - matrix(ci, nrow(Xi), ncol(Xi), byrow = TRUE))^2))
}

# BCSS
bcss <- 0
for (i in 1:k) {
  ni <- sum(clusters == i)
  ci <- centroids_mat[i, ]
  bcss <- bcss + ni * sum((ci - global_centroid)^2)
}

ch_index <- (bcss / (k - 1)) / (wcss / (n - k))

cat("WCSS:", wcss, "\n")
cat("BCSS:", bcss, "\n")
cat("Indice di Calinski–Harabasz:", ch_index, "\n")

# ================================
# SALVATAGGIO DATASET CON CLUSTER
# ================================

write.csv2(df_complete, DATASET_ORIGINALE, row.names = FALSE)
