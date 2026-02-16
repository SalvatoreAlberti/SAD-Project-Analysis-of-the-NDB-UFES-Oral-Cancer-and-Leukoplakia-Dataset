# ================================
# 0. LIBRERIE E CARICAMENTO DATI
# ================================

library(dplyr)


PROJECT_ROOT <- normalizePath("../../../../", winslash = "/")
DATA <- file.path(PROJECT_ROOT, "dataset")

DATASET_CLUSTER <- file.path(DATA, "dataset_modificato.csv")

df <- read.csv(DATASET_CLUSTER, header = TRUE, sep = ";")

# Variabile cluster
df$cluster <- factor(df$cluster)

# ================================
# 1. DEFINIZIONE OUTCOME ORDINALE
# ================================

# Costruzione del livello di rischio clinico (progressione)
df$risk_level <- factor(
  df$diagnosis,
  levels = c(
    "Leukoplakia without dysplasia",
    "Leukoplakia with dysplasia",
    "OSCC"
  ),
  ordered = TRUE
)

# Controlli
str(df$risk_level)
table(df$risk_level)

# ================================
# 2. TABELLA DI CONTINGENZA
# ================================

# Cluster × rischio clinico
tab_risk <- table(df$cluster, df$risk_level)
print(tab_risk)

# Percentuali per cluster (righe)
prop_risk <- prop.table(tab_risk, margin = 1) * 100
round(prop_risk, 1)

# ================================
# 3. VERIFICA DELLE IPOTESI (χ²)
# ================================

# Ipotesi nulla H0:
# Il rischio clinico è indipendente dal cluster morfologico

# Ipotesi alternativa H1:
# Il rischio clinico dipende dal cluster morfologico





chi_quadro<-chisq.test(tab_risk, simulate.p.value = TRUE, B = 20000)
chi_quadro$expected#dato che ci sono molti valori <5 non possiamo usare chi quadro e usiamo fisher

fisher_sim <- fisher.test(tab_risk, simulate.p.value = TRUE, B = 20000)
fisher_sim$p.value
fisher_sim

chi <- chisq.test(tab_risk, correct = FALSE)   # per ottenere la statistica chi-quadro
chi2 <- unname(chi$statistic)

n <- sum(tab_risk)
r <- nrow(tab_risk)
c <- ncol(tab_risk)

cramers_v <- sqrt(chi2 / (n * (min(r, c) - 1)))
cramers_v

tab_tobacco<-table(df$cluster,df$tobacco_use)
prop.table(tab_tobacco,margin = 1)*100

tab_alcol<-table(df$cluster,df$alcohol_consumption)
prop.table(tab_alcol,margin = 1)*100

tab_sun<-table(df$cluster,df$sun_exposure)
prop.table(tab_sun,margin = 1)*100

tab_gender<-table(df$cluster,df$gender)
prop.table(tab_gender,margin = 1)*100

tab_localization<-table(df$cluster,df$localization)
prop.table(tab_localization,margin = 1)*100

tab_eta<-table(df$cluster,df$age_group)
prop.table(tab_eta,margin = 1)*100

tab_skin<-table(df$cluster,df$skin_color)
prop.table(tab_skin,margin = 1)*100





