library(dplyr)
library(tidyr)
library(purrr)
library(knitr)

# ================================
# CARICAMENTO (come fai tu)
# ================================
setwd("C:/Users/miche/Desktop/Progetto SAD/SAD-Project-Analysis-of-the-NDB-UFES-Oral-Cancer-and-Leukoplakia-Dataset/R/EDA")

PROJECT_ROOT <- normalizePath("../../../", winslash = "/")
DATA <- file.path(PROJECT_ROOT, "dataset/NDB-UFES An oral cancer and leukoplakia dataset composed of histopathological images and patient data")
DATASET_ORIGINALE <- file.path(DATA, "ndb-ufes.csv")

df <- read.csv(DATASET_ORIGINALE, header = TRUE, sep = ",", stringsAsFactors = FALSE)

# ================================
# ESCLUSIONI (come vuoi tu)
# ================================
exclude <- c("public_id","lesion_id","patient_id","path","TaskII","TaskIII","TaskIV","larger_size")

# ================================
# SELEZIONE VARIABILI CATEGORICHE
# ================================
vars_all <- setdiff(names(df), exclude)
vars_all <- vars_all[sapply(df[vars_all], is.atomic)]

vars_cat <- vars_all[sapply(df[vars_all], function(x) is.character(x) || is.factor(x) || is.logical(x))]

# ================================
# CLEAN: sostituisci "" -> NA (oppure "Missing")
# ================================
# Opzione A (consigliata): "" diventa NA
df[vars_cat] <- lapply(df[vars_cat], function(x) {
  if (is.character(x)) x[x == ""] <- NA
  x
})

# Converti in factor dopo la pulizia
df[vars_cat] <- lapply(df[vars_cat], as.factor)

# ================================
# FUNZIONE: long per coppia (conteggi + %)
# ================================
make_bivar_desc <- function(data, v1, v2, useNA = "ifany") {
  tab <- table(data[[v1]], data[[v2]], useNA = useNA)
  counts <- as.data.frame(tab, stringsAsFactors = FALSE)
  
  if (ncol(counts) < 3) return(NULL)
  names(counts)[1:3] <- c("var1_level", "var2_level", "n")
  
  # FIX ULTERIORE: se rimane qualche "", rinominalo
  counts$var1_level <- ifelse(is.na(counts$var1_level) | counts$var1_level == "", "Missing", counts$var1_level)
  counts$var2_level <- ifelse(is.na(counts$var2_level) | counts$var2_level == "", "Missing", counts$var2_level)
  
  counts <- counts %>% mutate(var1 = v1, var2 = v2)
  
  tot <- sum(counts$n)
  if (tot == 0) return(NULL)
  
  counts <- counts %>%
    mutate(tot_pct = 100 * n / tot) %>%
    group_by(var1_level) %>%
    mutate(row_pct = if (sum(n) > 0) 100 * n / sum(n) else NA_real_) %>%
    ungroup() %>%
    group_by(var2_level) %>%
    mutate(col_pct = if (sum(n) > 0) 100 * n / sum(n) else NA_real_) %>%
    ungroup()
  
  list(var1 = v1, var2 = v2, tab = tab, long = counts)
}

# ================================
# CREA tutte le coppie
# ================================
pairs <- combn(vars_cat, 2, simplify = FALSE)
results <- map(pairs, \(p) make_bivar_desc(df, p[1], p[2], useNA = "ifany")) %>% compact()

bivar_long <- bind_rows(map(results, "long")) %>%
  relocate(var1, var2, var1_level, var2_level, n, tot_pct, row_pct, col_pct)

# ================================
# FUNZIONE: crea tabella WIDE per coppia
# ================================
make_wide_pair <- function(bivar_long, v1, v2, pct = c("row","col","tot")) {
  pct <- match.arg(pct)
  
  df_pair <- bivar_long %>%
    filter(var1 == v1, var2 == v2) %>%
    mutate(pct_value = case_when(
      pct == "row" ~ row_pct,
      pct == "col" ~ col_pct,
      TRUE ~ tot_pct
    )) %>%
    mutate(cell = sprintf("%d (%.1f%%)", n, pct_value)) %>%
    select(var1_level, var2_level, cell) %>%
    pivot_wider(
      names_from  = var2_level,
      values_from = cell,
      values_fill = "0 (0.0%)"
    ) %>%
    arrange(var1_level)
  
  df_pair
}

# ================================
# STAMPA: una tabella per coppia
# ================================
print_all_pairs <- function(bivar_long, pct = "row") {
  pairs_df <- bivar_long %>% distinct(var1, var2)
  
  walk2(pairs_df$var1, pairs_df$var2, \(v1, v2) {
    cat("\n\n==============================\n")
    cat(paste0("COPPIA: ", v1, " vs ", v2, "  [celle = n (", pct, "%)]\n"))
    cat("==============================\n\n")
    
    wide <- make_wide_pair(bivar_long, v1, v2, pct = pct)
    print(knitr::kable(wide, format = "simple"))
  })
}

# ESEGUI
print_all_pairs(bivar_long, pct = "row")



library(rstatix)   # per kruskal_test + effect size (opzionale)

# --- 0) set exclude qui ---
exclude <- c("public_id","lesion_id","patient_id","path","TaskII","TaskIII","TaskIV") 
# NB: NON mettere larger_size qui, perché è la target

target <- "larger_size"

# --- 1) prepara df: converti larger_size in numerico e pulisci ---
df2 <- df %>%
  mutate(
    !!target := as.numeric(gsub(",", ".", as.character(.data[[target]]))) # se hai virgole decimali
  )

# --- 2) variabili candidate: tutte tranne exclude e target ---
vars_all <- setdiff(names(df2), c(exclude, target))

# --- 3) tieni solo variabili "utili" come grouping:
# factor/character/logical oppure numeriche già discretizzate con pochi livelli
is_groupable <- function(x, max_levels = 30) {
  if (is.factor(x) || is.character(x) || is.logical(x)) return(TRUE)
  if (is.numeric(x) && dplyr::n_distinct(x, na.rm = TRUE) <= max_levels) return(TRUE)
  FALSE
}

vars_grp <- vars_all[sapply(df2[vars_all], is_groupable)]

# converto i grouping a factor (così kruskal è pulito)
df2[vars_grp] <- lapply(df2[vars_grp], as.factor)

# --- 4) funzione kruskal robusta ---
run_kruskal <- function(data, group_var, y = target, min_n_per_group = 2) {
  d <- data %>%
    select(all_of(c(y, group_var))) %>%
    filter(!is.na(.data[[y]]), !is.na(.data[[group_var]])) %>%
    mutate(!!group_var := droplevels(.data[[group_var]]))

  # serve almeno 2 gruppi
  if (nlevels(d[[group_var]]) < 2) return(NULL)

  # evita gruppi troppo piccoli
  tab <- table(d[[group_var]])
  if (any(tab < min_n_per_group)) return(NULL)

  # kruskal
  kt <- kruskal.test(reformulate(group_var, response = y), data = d)

  # effect size (epsilon squared) - opzionale
  # rstatix::kruskal_effsize richiede formula
  eff <- tryCatch(
    rstatix::kruskal_effsize(d, as.formula(paste(y, "~", group_var))),
    error = function(e) NULL
  )

  tibble(
    variable = group_var,
    n_used = nrow(d),
    k_groups = nlevels(d[[group_var]]),
    statistic_H = unname(kt$statistic),
    df = unname(kt$parameter),
    p_value = unname(kt$p.value),
    p_adj_bh = NA_real_,
    effsize = if (!is.null(eff)) eff$effsize else NA_real_,
    effsize_label = if (!is.null(eff)) eff$magnitude else NA_character_
  )
}

# --- 5) esegui su tutte le variabili ---
kruskal_results <- map_dfr(vars_grp, ~ run_kruskal(df2, .x)) %>%
  mutate(
    p_adj_bh = p.adjust(p_value, method = "BH"),
    significant_0_05 = p_value < 0.05,
    significant_adj_0_05 = p_adj_bh < 0.05
  ) %>%
  arrange(p_value)

# --- 6) stampa risultati ---
print(kruskal_results, n = Inf, width = Inf)

# --- 7) (opzionale) salva su CSV ---
# write.csv(kruskal_results, "kruskal_larger_size_vs_all.csv", row.names = FALSE)

# --- 8) (opzionale) mostra i riassunti descrittivi per la top-N variabili più significative ---
topN <- 5
top_vars <- head(kruskal_results$variable, topN)

desc_by_group <- map_dfr(top_vars, function(v) {
  df2 %>%
    select(all_of(c(target, v))) %>%
    filter(!is.na(.data[[target]]), !is.na(.data[[v]])) %>%
    group_by(.data[[v]]) %>%
    summarise(
      variable = v,
      group = as.character(first(.data[[v]])),
      n = n(),
      median = median(.data[[target]]),
      iqr = IQR(.data[[target]]),
      .groups = "drop"
    )
})

print(desc_by_group, n = Inf, width = Inf)



library(dplyr)
library(purrr)
library(knitr)
library(forcats)

target <- "larger_size"

# --- 1) prepara una copia con larger_size numerica ---
df_num <- df %>%
  mutate(
    !!target := as.numeric(gsub(",", ".", as.character(.data[[target]])))
  )

# --- 2) variabili da confrontare: tutte tranne exclude, ma ESCLUDI target dalla lista ---
vars_compare <- setdiff(names(df_num), exclude)
# se in exclude hai larger_size, qui è già escluso, ma sicurezza:
vars_compare <- setdiff(vars_compare, target)

# --- 3) tieni solo variabili categoriche (character/factor/logical) ---
vars_cat2 <- vars_compare[
  sapply(df_num[vars_compare], function(x) is.character(x) || is.factor(x) || is.logical(x))
]

# pulizia: "" -> NA e factor
df_num[vars_cat2] <- lapply(df_num[vars_cat2], function(x) {
  if (is.character(x)) x[x == ""] <- NA
  as.factor(x)
})

# --- 4) funzione descrittiva: stats di larger_size per livelli della variabile v ---
desc_larger_by_group <- function(data, group_var, y = target) {
  d <- data %>%
    select(all_of(c(y, group_var))) %>%
    mutate(
      !!group_var := fct_explicit_na(.data[[group_var]], na_level = "Missing")
    ) %>%
    filter(!is.na(.data[[y]]))  # per calcolare statistiche ha senso togliere NA di larger_size
  
  # Se rimane un solo livello, la tabella non dice molto (ma puoi anche stamparla lo stesso)
  # if (nlevels(d[[group_var]]) < 2) return(NULL)
  
  out <- d %>%
    group_by(.data[[group_var]]) %>%
    summarise(
      n = n(),
      mean = mean(.data[[y]], na.rm = TRUE),
      sd = sd(.data[[y]], na.rm = TRUE),
      median = median(.data[[y]], na.rm = TRUE),
      iqr = IQR(.data[[y]], na.rm = TRUE),
      min = min(.data[[y]], na.rm = TRUE),
      max = max(.data[[y]], na.rm = TRUE),
      .groups = "drop"
    ) %>%
    rename(level = 1) %>%  # la prima colonna (nome livello) viene rinominata
    mutate(variable = group_var) %>%
    relocate(variable, level)
  
  # Riga totale
  total <- tibble(
    variable = group_var,
    level = "TOTAL",
    n = sum(out$n),
    mean = mean(d[[y]], na.rm = TRUE),
    sd = sd(d[[y]], na.rm = TRUE),
    median = median(d[[y]], na.rm = TRUE),
    iqr = IQR(d[[y]], na.rm = TRUE),
    min = min(d[[y]], na.rm = TRUE),
    max = max(d[[y]], na.rm = TRUE)
  )
  
  bind_rows(out, total)
}

# --- 5) calcola tutte le tabelle descrittive ---
desc_all <- map(vars_cat2, ~ desc_larger_by_group(df_num, .x)) %>%
  compact()

# --- 6) stampa: una tabella per variabile ---
print_desc_tables <- function(desc_list, digits = 2) {
  walk(desc_list, function(tab) {
    varname <- unique(tab$variable)
    cat("\n\n==============================\n")
    cat(paste0("larger_size vs ", varname, "  [statistiche descrittive per livello]\n"))
    cat("==============================\n\n")
    
    tab2 <- tab %>%
      mutate(across(where(is.numeric), ~ round(.x, digits)))
    
    print(knitr::kable(tab2, format = "simple"))
  })
}

# ESEGUI STAMPA
print_desc_tables(desc_all, digits = 2)
