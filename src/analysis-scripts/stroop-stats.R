# Unified Stroop Pipeline
# Consolidates EDA + paired stats workflows into one script.

suppressPackageStartupMessages({
    library(dplyr)
    library(tidyr)
    library(tibble)
    library(ggplot2)
    library(patchwork)
    library(lme4)
    library(lmerTest)
    # pwr may not be installed in all environments; check availability
    PWR_AVAILABLE <- requireNamespace("pwr", quietly = TRUE)
    if (!PWR_AVAILABLE) message("Package 'pwr' not available: power columns will be NA")
    library(readr)
})

OUTPUT_DIR <- "/Users/elise/Library/CloudStorage/OneDrive-TheUniversityofColoradoDenver/Desktop/paired-tavns-analysis/analyzed-data"
EXPERIMENTS <- c("SCWT", "StroopSquared")
CONDITION_LEVELS <- c("sham", "taVNS")
CONDITION_COLORS <- c(sham = "#858585", taVNS = "#5252ff", `taVNS->sham` = "#e74c3c", `sham->taVNS` = "#3498db")

EXCLUDE_SUBJECTS <- c("")
EXCLUDE_SUBJECTS_BY_EXPERIMENT <- list(
    SCWT = character(0),
    StroopSquared = c("ERC22")
)
ANALYSIS_PARTICIPANT_LIMIT <- 1000

theme_set(
    theme_minimal() +
        theme(
            axis.line = element_line(linewidth = 1),
            axis.text = element_text(size = 12),
            axis.title = element_text(size = 12),
            axis.ticks.length = unit(0.25, "cm"),
            axis.ticks = element_line(linewidth = 1),
            plot.title = element_text(hjust = 0.5, face = "bold"),
            plot.subtitle = element_text(hjust = 0.5, size = 10),
            panel.grid.major = element_blank(),
            panel.grid.minor = element_blank(),
            legend.position = "none"
        )
)
update_geom_defaults("point", list(size = 1, shape = 3, stroke = 0.5))

sem <- function(x) {
  sd(x, na.rm = TRUE) / sqrt(length(na.omit(x)))
}

limit_subject_subset <- function(data_df, n_subjects = ANALYSIS_PARTICIPANT_LIMIT) {
    if (is.na(n_subjects) || n_subjects <= 0) {
        return(data_df)
    }

    selected_subjects <- data_df %>%
        dplyr::distinct(.data$subject) %>%
        dplyr::arrange(as.character(.data$subject)) %>%
        dplyr::slice_head(n = n_subjects) %>%
        dplyr::pull(.data$subject) %>%
        as.character()

    message(
        "Limiting analysis to ", length(selected_subjects),
        " participants: ", paste(selected_subjects, collapse = ", ")
    )

    data_df %>% dplyr::filter(.data$subject %in% selected_subjects)
}

# Format p-values into categories for small values
format_pval_label <- function(p) {
    if (is.na(p)) return(NA_character_)
    if (p < 0.0001) return("p<0.0001")
    if (p < 0.001) return("p<0.001")
    if (p < 0.01) return("p<0.01")
    if (p < 0.05) return("p<0.05")
    return(paste0("p=", round(p, 3)))
}

prep_day_dir <- function() {
    today <- format(Sys.Date(), "%Y%m%d")
    day_dir <- file.path(OUTPUT_DIR, today)
    if (!dir.exists(day_dir)) dir.create(day_dir, recursive = TRUE)
    day_dir
}

# ---- Shared data load/prep ----

find_latest_trial_tables_dir <- function(output_root = OUTPUT_DIR) {
    dirs <- list.dirs(output_root, recursive = FALSE, full.names = TRUE)
    dated <- dirs[grepl("^\\d{8}$", basename(dirs))]
    candidates <- dated[dir.exists(file.path(dated, "trial_tables"))]
    if (!length(candidates)) {
        return(NA_character_)
    }
    candidates[order(basename(candidates), decreasing = TRUE)][1]
}

resolve_trial_tables_dir <- function(trial_tables_dir = NULL, output_root = OUTPUT_DIR) {
    if (!is.null(trial_tables_dir) && nzchar(trial_tables_dir)) {
        if (basename(trial_tables_dir) == "trial_tables") {
            return(trial_tables_dir)
        }
        return(file.path(trial_tables_dir, "trial_tables"))
    }

    latest_day_dir <- find_latest_trial_tables_dir(output_root)
    if (is.na(latest_day_dir)) {
        return(NA_character_)
    }
    file.path(latest_day_dir, "trial_tables")
}

load_trial_table_data <- function(trial_tables_dir, experiment_type) {
    if (is.na(trial_tables_dir) || !dir.exists(trial_tables_dir)) {
        return(tibble())
    }

    expected <- file.path(trial_tables_dir, sprintf("trial_table_%s.csv", experiment_type))
    candidates <- c(
        expected,
        file.path(trial_tables_dir, sprintf("trial_table_%s.csv", gsub("[^A-Za-z0-9_-]", "_", experiment_type)))
    )
    file <- candidates[file.exists(candidates)][1]
    if (is.na(file)) {
        return(tibble())
    }

    readr::read_csv(file, show_col_types = FALSE)
}

prepare_data <- function(df, experiment_type) {
    df %>%
        filter(.data$condition != "practice") %>%
        mutate(
            subject = factor(.data$id),
            order = factor(.data$order, levels = c("STTS", "TSST")),
            condition = factor(.data$condition, levels = CONDITION_LEVELS),
            block = as.numeric(.data$block),
            trial = as.integer(.data$trial),
            congruent_raw = as.character(.data$congruent),
            correct = ifelse(.data$correct %in% c("True", "TRUE", "true", "1", 1), 1L, 0L),
            prev_correct = lag(.data$correct),
            prev_rt = lag(.data$rt),
            current_mA = as.numeric(.data$current_mA),
            percent_threshold = factor(.data$percent_threshold, ordered = TRUE),
            freq = factor(.data$frequency, ordered = TRUE),
            rating = factor(.data$rating, ordered = TRUE),
            score = as.numeric(.data$score),
            rt = as.numeric(.data$rt)
        ) %>%
        mutate(
            congruent_norm = dplyr::case_when(
                experiment_type == "StroopSquared" ~ dplyr::case_when(
                    .data$congruent_raw %in% c("cueCongruent_responsesCongruent", "stimCongruent_responsesCongruent") ~ "congruent",
                    .data$congruent_raw %in% c("cueIncongruent_responsesIncongruent", "stimIncongruent_responsesIncongruent") ~ "incongruent",
                    .data$congruent_raw %in% c("cueCongruent_responsesIncongruent", "stimCongruent_responsesIncongruent") ~ "responses incongruent",
                    .data$congruent_raw %in% c("cueIncongruent_responsesCongruent", "stimIncongruent_responsesCongruent") ~ "cue incongruent"
                ),
                .data$congruent_raw %in% c("TRUE", "True", "true", "1", "T") ~ "congruent",
                .data$congruent_raw %in% c("FALSE", "False", "false", "0", "F") ~ "incongruent",
                TRUE ~ as.character(.data$congruent_raw)
            ),
            # NEW: Standardize RT filtering (200ms to 3s) for correct trials only
            rt_clean = ifelse(.data$correct == 1 & .data$rt >= 0.200 & .data$rt <= 3.0, .data$rt, NA_real_)
        )
}

# ---- EDA ----

summarise_block_level <- function(df) {
    df %>%
        group_by(.data$subject, .data$order, .data$condition, .data$block, congruent = .data$congruent_norm) %>%
        summarise(
            block_rt_mean = mean(.data$rt_clean, na.rm = TRUE), # Updated to use rt_clean
            block_acc_mean = mean(.data$correct, na.rm = TRUE),
            block_ies_mean = ifelse(
                mean(.data$correct, na.rm = TRUE) > 0,
                mean(.data$rt_clean, na.rm = TRUE) / mean(.data$correct, na.rm = TRUE),
                NA_real_
            ),
            block_score = {
                block_scores <- .data$score[!is.na(.data$score)]
                if (length(block_scores) == 0) NA_real_ else dplyr::last(block_scores)
            },
            .groups = "drop"
        )
}

# ---- Trial-Level Modeling ----

run_trial_level_models <- function(df, out_path) {
    
    # 1. Reaction Time LMM
    df_rt <- df %>% dplyr::filter(!is.na(rt_clean))
    
    rt_model <- tryCatch({
        lmerTest::lmer(
            rt_clean ~ condition * congruent_norm + condition*order + condition * block + (1 + condition| subject), 
            data = df_rt
        )
    }, error = function(e) {
        message("Error fitting RT LMM: ", e$message)
        return(NULL)
    })
    
    # 2. Accuracy GLMM
    acc_model <- tryCatch({
        lme4::glmer(
            correct ~ condition * congruent_norm + condition*order + condition * block + (1 + condition| subject), 
            data = df, 
            family = binomial,
            control = lme4::glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5))
        )
    }, error = function(e) {
        message("Error fitting Accuracy GLMM: ", e$message)
        return(NULL)
    })

    # IES
    
    # Export summaries to a text file
    sink(out_path)
    cat("=========================================\n")
    cat("        TRIAL-LEVEL MIXED MODELS         \n")
    cat("=========================================\n\n")
    
    cat("--- Reaction Time (LMM) ---\n")
    if (!is.null(rt_model)) {
        print(summary(rt_model))
    } else {
        cat("Model failed to converge or fit.\n")
    }
    
    cat("\n\n--- Accuracy (GLMM Logit) ---\n")
    if (!is.null(acc_model)) {
        print(summary(acc_model))
    } else {
        cat("Model failed to converge or fit.\n")
    }
    sink()
    
    list(rt_model = rt_model, acc_model = acc_model)
}

# ---- Block-Level Modeling ----

run_block_level_models <- function(block_summary, out_path) {
    
    # Filter out missing data
    df_block <- block_summary %>% 
        dplyr::filter(!is.na(block_rt_mean), !is.na(congruent))
    
    # 1. Block Reaction Time LMM
    # Tests if condition alters the effect of congruency over time (block)
    block_rt_model <- tryCatch({
        lmerTest::lmer(
            block_rt_mean ~ condition * congruent + condition * block + condition * order + (1+condition| subject), 
            data = df_block
        )
    }, error = function(e) {
        message("Error fitting Block RT LMM: ", e$message)
        return(NULL)
    })
    
    # 2. Block Accuracy LMM
    # Note: Accuracy is a bounded proportion (0-1). While a standard LMM is 
    # often robust enough for block averages in cognitive tasks, extreme values 
    # might violate normality.
    block_acc_model <- tryCatch({
        lmerTest::lmer(
            block_acc_mean ~ condition * congruent + condition * block + condition * order + (1+condition| subject), 
            data = df_block
        )
    }, error = function(e) {
        message("Error fitting Block Accuracy LMM: ", e$message)
        return(NULL)
    })

    # 3. Block Inverse Efficiency Score (IES) LMM
    # IES combines RT and Accuracy, making it a great macro-level metric 
    # for overall cognitive cost.
    block_ies_model <- tryCatch({
        lmerTest::lmer(
            block_ies_mean ~ condition * congruent + condition * block + condition * order + (1+condition| subject), 
            data = df_block
        )
    }, error = function(e) {
        message("Error fitting Block IES LMM: ", e$message)
        return(NULL)
    })
    
    # Export summaries to a text file
    sink(out_path)
    cat("=========================================\n")
    cat("        BLOCK-LEVEL MIXED MODELS         \n")
    cat("=========================================\n\n")
    
    cat("--- Block Reaction Time (LMM) ---\n")
    if (!is.null(block_rt_model)) print(summary(block_rt_model)) else cat("Model failed.\n")
    
    cat("\n\n--- Block Accuracy (LMM) ---\n")
    if (!is.null(block_acc_model)) print(summary(block_acc_model)) else cat("Model failed.\n")
    
    cat("\n\n--- Block IES (LMM) ---\n")
    if (!is.null(block_ies_model)) print(summary(block_ies_model)) else cat("Model failed.\n")
    
    sink()
    
    list(rt_model = block_rt_model, acc_model = block_acc_model, ies_model = block_ies_model)
}

# ---- Stats ----

compute_percent_change_contrasts <- function(block_summary) {
    if (nrow(block_summary) == 0) return(tibble())
    
    metrics <- c("block_rt_mean", "block_acc_mean", "block_ies_mean")
    rows <- block_summary %>%
        dplyr::group_by(.data$subject, .data$order, .data$condition, .data$block) %>%
        dplyr::group_split() %>%
        lapply(function(block_df) {
            baseline <- block_df %>% dplyr::filter(.data$congruent == "congruent") %>% dplyr::slice(1)
            if (nrow(baseline) == 0) return(NULL)

            contrast_rows <- block_df %>% dplyr::filter(.data$congruent != "congruent")
            if (nrow(contrast_rows) == 0) return(NULL)

            lapply(metrics, function(metric) {
                base <- baseline[[metric]][1]
                if (!is.finite(base) || base == 0) return(NULL)

                pct_change <- (contrast_rows[[metric]] - base) / base * 100
                tibble::tibble(
                    subject = contrast_rows$subject,
                    order = contrast_rows$order,
                    condition = contrast_rows$condition,
                    block = contrast_rows$block,
                    trial_type = as.character(contrast_rows$congruent),
                    metric = dplyr::recode(metric,
                        block_rt_mean = "Percent Change RT (%)",
                        block_acc_mean = "Percent Change Accuracy (%)",
                        block_ies_mean = "Percent Change IES (%)"
                    ),
                    difference = pct_change
                ) %>% dplyr::filter(!is.na(.data$difference))
            })
        })

    rows <- unlist(rows, recursive = FALSE)
    rows <- Filter(Negate(is.null), rows)
    if (!length(rows)) return(tibble())
    dplyr::bind_rows(rows)
}

subject_trialtype_means_for_contrasts <- function(diffs) {
    if (nrow(diffs) == 0) return(tibble())

    diffs %>%
        dplyr::mutate(
            trial_type = factor(
                .data$trial_type,
                levels = c("cue incongruent", "responses incongruent", "incongruent")
            )
        ) %>%
        dplyr::group_by(.data$metric, .data$subject, .data$condition, .data$trial_type) %>%
        dplyr::summarise(mean_value = mean(.data$difference, na.rm = TRUE), .groups = "drop")
}

subject_condition_means_for_metrics <- function(block_summary) {
    metrics <- c("block_rt_mean", "block_acc_mean", "block_ies_mean", "block_score")
    long <- block_summary %>%
        tidyr::pivot_longer(cols = dplyr::all_of(metrics), names_to = "metric", values_to = "value") %>%
        dplyr::mutate(metric = dplyr::recode(metric,
            block_rt_mean = "RT (s)",
            block_acc_mean = "Accuracy (%)",
            block_ies_mean = "IES (s)",
            block_score = "Score"
        ))
    long %>%
        dplyr::group_by(metric, subject, condition) %>%
        dplyr::summarise(mean_value = mean(value, na.rm = TRUE), .groups = "drop")
}

subject_condition_means_for_contrasts <- function(diffs) {
    if (nrow(diffs) == 0) return(tibble())
    
    diffs %>%
        dplyr::group_by(metric, subject, condition) %>%
        dplyr::summarise(mean_value = mean(difference, na.rm = TRUE), .groups = "drop")
}

compute_transition_deltas_contrasts <- function(diffs) {
    if (nrow(diffs) == 0) return(tibble())
    
    agg <- diffs %>%
        dplyr::filter(!is.na(.data$block)) %>%
        dplyr::group_by(.data$subject, .data$order, .data$block, .data$metric) %>%
        dplyr::summarise(pct_change = mean(.data$difference, na.rm = TRUE), .groups = "drop")

    out <- lapply(unique(agg$metric), function(m) {
        wide <- agg %>%
            dplyr::filter(.data$metric == m) %>%
            tidyr::pivot_wider(names_from = .data$block, values_from = .data$pct_change)
        if (!all(c("1", "2", "3", "4") %in% names(wide))) return(NULL)
        
        d12 <- wide[["2"]] - wide[["1"]]
        d34 <- wide[["4"]] - wide[["3"]]
        t_to_s <- ifelse(wide$order == "TSST", d12, d34)
        s_to_t <- ifelse(wide$order == "TSST", d34, d12)
        tibble(
            metric = m,
            subject = wide$subject,
            order = wide$order,
            delta_T_to_S = t_to_s,
            delta_S_to_T = s_to_t
        )
    })

    out <- Filter(Negate(is.null), out)
    if (!length(out)) return(tibble())
    dplyr::bind_rows(out)
}

subject_transition_means_for_metrics <- function(trans_deltas) {
    if (nrow(trans_deltas) == 0) return(tibble())
    
    trans_long <- trans_deltas %>%
        tidyr::pivot_longer(
            cols = c(delta_T_to_S, delta_S_to_T),
            names_to = "condition",
            values_to = "value"
        ) %>%
        dplyr::mutate(
            condition = dplyr::recode(condition,
                delta_T_to_S = "taVNS->sham",
                delta_S_to_T = "sham->taVNS"
            ),
            condition = factor(condition, levels = c("taVNS->sham", "sham->taVNS")),
            subject = as.character(subject)
        )

    trans_long %>%
        dplyr::group_by(metric, subject, condition) %>%
        dplyr::summarise(mean_value = mean(value, na.rm = TRUE), .groups = "drop")
}

run_paired_tests <- function(means_df) {
    conds <- sort(unique(as.character(means_df$condition)))
    if (length(conds) != 2) return(tibble())

    if (all(c("sham", "taVNS") %in% conds)) {
        x_name <- "sham"
        y_name <- "taVNS"
    } else if (all(c("taVNS->sham", "sham->taVNS") %in% conds)) {
        x_name <- "taVNS->sham"
        y_name <- "sham->taVNS"
    } else {
        x_name <- conds[1]
        y_name <- conds[2]
    }

    wide <- means_df %>% tidyr::pivot_wider(names_from = condition, values_from = mean_value)
    if (!all(c(x_name, y_name) %in% names(wide))) return(tibble())
    
    wide <- wide %>% dplyr::filter(!is.na(.data[[x_name]]), !is.na(.data[[y_name]]))

    results <- wide %>% dplyr::group_by(metric) %>% dplyr::group_split()
    
    out <- lapply(results, function(dfm) {
        x <- dfm[[x_name]]
        y <- dfm[[y_name]]
        if (length(x) < 2 || length(y) < 2) return(NULL)

        d <- y - x
        sh <- tryCatch(stats::shapiro.test(d), error = function(e) NULL)
        t_res <- tryCatch(stats::t.test(y, x, paired = TRUE), error = function(e) NULL)
        w_res <- tryCatch(stats::wilcox.test(y, x, paired = TRUE, exact = FALSE), error = function(e) NULL)
        ci_low <- if (!is.null(t_res) && !is.null(t_res$conf.int)) as.numeric(t_res$conf.int[1]) else NA_real_
        ci_high <- if (!is.null(t_res) && !is.null(t_res$conf.int)) as.numeric(t_res$conf.int[2]) else NA_real_

        mean_diff <- mean(d, na.rm = TRUE)
        sd_diff <- stats::sd(d, na.rm = TRUE)
        sem_diff <- sem(d)
        n_pairs <- length(na.omit(d))
        cohens_d <- if (!is.na(sd_diff) && sd_diff > 0) mean_diff / sd_diff else NA_real_
        power_t <- NA_real_
        
        if (!is.null(t_res) && !is.na(cohens_d) && n_pairs > 1 && exists("PWR_AVAILABLE") && PWR_AVAILABLE) {
            power_t <- tryCatch(
                pwr::pwr.t.test(d = cohens_d, n = n_pairs, sig.level = 0.05, type = "paired", alternative = "two.sided")$power,
                error = function(e) NA_real_
            )
        }

        tibble(
            metric = unique(dfm$metric),
            n_pairs = length(d),
            mean_sham = mean(x, na.rm = TRUE),
            sem_sham = sem(x),
            mean_taVNS = mean(y, na.rm = TRUE),
            sem_taVNS = sem(y),
            mean_diff = mean_diff,
            sd_diff = sd_diff,
            sem_diff = sem_diff,
            cohens_d = cohens_d,
            power_t = power_t,
            shapiro_W = if (!is.null(sh)) unname(sh$statistic) else NA_real_,
            shapiro_p = if (!is.null(sh)) sh$p.value else NA_real_,
            normality = if (!is.null(sh)) ifelse(sh$p.value >= 0.05, "not-rejected", "rejected") else NA_character_,
            ci_95_low = ci_low,
            ci_95_high = ci_high,
            t_stat = if (!is.null(t_res)) unname(t_res$statistic) else NA_real_,
            t_p = if (!is.null(t_res)) t_res$p.value else NA_real_,
            w_stat = if (!is.null(w_res)) unname(w_res$statistic) else NA_real_,
            w_p = if (!is.null(w_res)) w_res$p.value else NA_real_
        )
    })

    out <- Filter(Negate(is.null), out)
    if (!length(out)) return(tibble())
    dplyr::bind_rows(out)
}


save_paired_plots_by_condition <- function(means_df, title, pdf_path, tests_df = NULL, extra_plot = NULL) {
    if (nrow(means_df) == 0) {
        return(invisible(NULL))
    }
    # Detect condition type and use appropriate levels
    unique_conds <- unique(as.character(means_df$condition))
    if (all(c("sham", "taVNS") %in% unique_conds)) {
        cond_levels <- c("sham", "taVNS")
    } else if (all(c("taVNS->sham", "sham->taVNS") %in% unique_conds)) {
        cond_levels <- c("taVNS->sham", "sham->taVNS")
    } else {
        cond_levels <- sort(unique_conds)
    }
    
    df <- means_df %>% mutate(condition = factor(condition, levels = cond_levels))
    metrics <- unique(df$metric)
    grDevices::pdf(pdf_path, width = 7.5/3, height = 10/4)
    on.exit(grDevices::dev.off(), add = TRUE)

    for (m in metrics) {
        df_m <- df %>% dplyr::filter(.data$metric == m)
        cond_summary <- df_m %>%
            group_by(condition) %>%
            summarise(
                mean = mean(mean_value, na.rm = TRUE),
                sem = sem(mean_value),
                .groups = "drop"
            )

        sig_label <- NULL
        if (!is.null(tests_df) && nrow(tests_df)) {
            row <- tests_df %>%
                dplyr::filter(.data$metric == m) %>%
                dplyr::slice(1)
            if (nrow(row)) {
                test <- if (!is.na(row$shapiro_p) && row$shapiro_p >= 0.05) "paired t-test" else "wilcoxon"
                pval <- if (!is.na(row$normality) && row$normality == "not-rejected") row$t_p else row$w_p
                if (!is.na(pval)) sig_label <- paste0(format_pval_label(pval), " (", test, ")")
            }
        }

        p <- ggplot(df_m, aes(x = condition, y = mean_value, group = subject, color = condition)) +
            geom_line(alpha = 0.2, position = position_dodge(width = 0.1), color = "grey40") +
            geom_point(alpha = 0.75, position = position_dodge(width = 0.1)) +
            geom_point(
                data = cond_summary, aes(x = condition, y = mean, color = condition),
                inherit.aes = FALSE, stroke = 1
            ) +
            geom_errorbar(
                data = cond_summary,
                aes(x = condition, ymin = mean - sem, ymax = mean + sem, color = condition),
                inherit.aes = FALSE, width = 0.15, linewidth = 1
            ) +
            scale_color_manual(values = CONDITION_COLORS) +
            labs(y = m, x = NULL)

        # enforce axis limits so no points fall outside highest/lowest tick marks
        y_min <- suppressWarnings(min(c(df_m$mean_value, cond_summary$mean - cond_summary$sem), na.rm = TRUE))
        y_max <- suppressWarnings(max(c(df_m$mean_value, cond_summary$mean + cond_summary$sem), na.rm = TRUE))
        if (is.finite(y_min) && is.finite(y_max) && y_min < y_max) {
            brks <- pretty(c(y_min, y_max), n = 4)
            lims <- range(brks)
            p <- p + scale_y_continuous(limits = lims, breaks = brks)
        }

        if (!is.null(sig_label)) {
            y_data_max <- suppressWarnings(max(c(df_m$mean_value, cond_summary$mean + cond_summary$sem), na.rm = TRUE))
            if (is.finite(y_data_max)) {
                p <- p +
                    labs(subtitle = sig_label)
            }
        }
        print(p)
    }

    if (!is.null(extra_plot)) {
        if (is.list(extra_plot)) {
            invisible(lapply(extra_plot, print))
        } else {
            print(extra_plot)
        }
    }
}

save_congruency_contrast_by_condition_pdf <- function(means_df, pdf_path, tests_df = NULL) {
    if (nrow(means_df) == 0) {
        return(invisible(NULL))
    }

    # Detect condition type and use appropriate levels
    unique_conds <- unique(as.character(means_df$condition))
    if (all(c("sham", "taVNS") %in% unique_conds)) {
        cond_levels <- c("sham", "taVNS")
    } else if (all(c("taVNS->sham", "sham->taVNS") %in% unique_conds)) {
        cond_levels <- c("taVNS->sham", "sham->taVNS")
    } else {
        cond_levels <- sort(unique_conds)
    }
    
    df <- means_df %>% mutate(condition = factor(condition, levels = cond_levels))
    metrics <- unique(df$metric)

    grDevices::pdf(pdf_path, width = 7.5/3, height = 10/4)
    on.exit(grDevices::dev.off(), add = TRUE)

    for (m in metrics) {
        df_m <- df %>% dplyr::filter(.data$metric == m)
        cond_summary <- df_m %>%
            dplyr::group_by(.data$condition) %>%
            dplyr::summarise(
                mean = mean(.data$mean_value, na.rm = TRUE),
                sem = sem(.data$mean_value),
                .groups = "drop"
            )

        sig_label <- NULL
        if (!is.null(tests_df) && nrow(tests_df)) {
            row <- tests_df %>%
                dplyr::filter(.data$metric == m) %>%
                dplyr::slice(1)
            if (nrow(row)) {
                test <- if (!is.na(row$shapiro_p) && row$shapiro_p >= 0.05) "paired t-test" else "wilcoxon"
                pval <- if (!is.na(row$normality) && row$normality == "not-rejected") row$t_p else row$w_p
                if (!is.na(pval)) sig_label <- paste0(format_pval_label(pval), " (", test, ")")
            }
        }

        p <- ggplot(df_m, aes(x = condition, y = mean_value, group = subject, color = condition)) +
            geom_hline(yintercept = 0, linetype = "dotted", color = "grey50", linewidth = 0.75) +
            geom_line(alpha = 0.2, color = "grey40") +
            geom_point(
                data = cond_summary, aes(x = condition, y = mean, color = condition),
                inherit.aes = FALSE, stroke = 1
            ) +
            geom_errorbar(
                data = cond_summary,
                aes(x = condition, ymin = mean - sem, ymax = mean + sem, color = condition),
                inherit.aes = FALSE, width = 0.15, linewidth = 1
            ) +
            scale_color_manual(values = CONDITION_COLORS) +
            labs(
                y = m,
                x = NULL
            ) +
            theme(plot.title = element_text(hjust = 0.5, face = "bold"))

        # enforce axis limits so no points fall outside highest/lowest tick marks
        y_min <- suppressWarnings(min(c(df_m$mean_value, cond_summary$mean - cond_summary$sem), na.rm = TRUE))
        y_max <- suppressWarnings(max(c(df_m$mean_value, cond_summary$mean + cond_summary$sem), na.rm = TRUE))
        if (is.finite(y_min) && is.finite(y_max) && y_min < y_max) {
            brks <- pretty(c(y_min, y_max), n = 4)
            lims <- range(brks)
            p <- p + scale_y_continuous(limits = lims, breaks = brks)
        }

        if (!is.null(sig_label)) {
            y_data_max <- suppressWarnings(max(c(df_m$mean_value, cond_summary$mean + cond_summary$sem), na.rm = TRUE))
            if (is.finite(y_data_max)) {
                p <- p +
                    labs(subtitle = sig_label)
            }
        }

        print(p)
    }
}

save_congruency_contrast_by_trial_type_pdf <- function(means_df, pdf_path) {
    if (nrow(means_df) == 0) {
        return(invisible(NULL))
    }

    unique_conds <- unique(as.character(means_df$condition))
    if (all(c("sham", "taVNS") %in% unique_conds)) {
        cond_levels <- c("sham", "taVNS")
    } else if (all(c("taVNS->sham", "sham->taVNS") %in% unique_conds)) {
        cond_levels <- c("taVNS->sham", "sham->taVNS")
    } else {
        cond_levels <- sort(unique_conds)
    }

    df <- means_df %>%
        dplyr::mutate(
            condition = factor(.data$condition, levels = cond_levels),
            trial_type = factor(
                .data$trial_type,
                levels = c("cue incongruent", "responses incongruent", "incongruent")
            )
        )

    metrics <- unique(df$metric)
    grDevices::pdf(pdf_path, width = 7.5/2, height = 10/4)
    on.exit(grDevices::dev.off(), add = TRUE)

    for (m in metrics) {
        df_m <- df %>% dplyr::filter(.data$metric == m)
        cond_summary <- df_m %>%
            dplyr::group_by(.data$condition, .data$trial_type) %>%
            dplyr::summarise(
                mean = mean(.data$mean_value, na.rm = TRUE),
                sem = sem(.data$mean_value),
                .groups = "drop"
            )

        p <- ggplot(df_m, aes(x = trial_type, y = mean_value, color = condition, group = interaction(subject, condition))) +
            geom_hline(yintercept = 0, linetype = "dotted", color = "grey50", linewidth = 0.75) +
            geom_line(alpha = 0.25, linewidth = 0.5, position = position_dodge(width = 0.15)) +
            geom_point(alpha = 0.7, position = position_dodge(width = 0.15)) +
            geom_point(
                data = cond_summary,
                aes(x = trial_type, y = mean, color = condition),
                inherit.aes = FALSE,
                size = 2,
                stroke = 1,
                position = position_dodge(width = 0.15)
            ) +
            geom_errorbar(
                data = cond_summary,
                aes(x = trial_type, ymin = mean - sem, ymax = mean + sem, color = condition),
                inherit.aes = FALSE,
                width = 0.15,
                linewidth = 1,
                position = position_dodge(width = 0.15)
            ) +
            scale_color_manual(values = CONDITION_COLORS) +
            labs(
                x = NULL,
                y = m
            ) 

        y_min <- suppressWarnings(min(c(df_m$mean_value, cond_summary$mean - cond_summary$sem), na.rm = TRUE))
        y_max <- suppressWarnings(max(c(df_m$mean_value, cond_summary$mean + cond_summary$sem), na.rm = TRUE))
        if (is.finite(y_min) && is.finite(y_max) && y_min < y_max) {
            brks <- pretty(c(y_min, y_max), n = 4)
            lims <- range(brks)
            p <- p + scale_y_continuous(limits = lims, breaks = brks)
        }

        print(p)
    }
}

save_score_by_condition_pdf <- function(block_summary, pdf_path) {
    if (nrow(block_summary) == 0) {
        return(invisible(NULL))
    }

    # Detect condition type and use appropriate levels
    unique_conds <- unique(as.character(block_summary$condition))
    if (all(c("sham", "taVNS") %in% unique_conds)) {
        cond_levels <- c("sham", "taVNS")
    } else if (all(c("taVNS->sham", "sham->taVNS") %in% unique_conds)) {
        cond_levels <- c("taVNS->sham", "sham->taVNS")
    } else {
        cond_levels <- sort(unique_conds)
    }
    
    df <- block_summary %>%
        dplyr::filter(!is.na(.data$condition), !is.na(.data$block), !is.na(.data$block_score)) %>%
        dplyr::mutate(condition = factor(.data$condition, levels = cond_levels))

    if (nrow(df) == 0) {
        return(invisible(NULL))
    }

    subject_means <- df %>%
        dplyr::group_by(.data$subject, .data$condition) %>%
        dplyr::summarise(score = mean(.data$block_score, na.rm = TRUE), .groups = "drop")

    condition_means <- subject_means %>%
        dplyr::group_by(.data$condition) %>%
        dplyr::summarise(
            mean = mean(.data$score, na.rm = TRUE),
            sem = sem(.data$score),
            .groups = "drop"
        )

    grDevices::pdf(pdf_path, width = 7.5/3, height = 10/4)
    on.exit(grDevices::dev.off(), add = TRUE)

    p <- ggplot(subject_means, aes(x = .data$condition, y = .data$score, group = .data$subject)) +
        geom_line(alpha = 0.2, linewidth = 0.5, color = "grey70") +
        geom_point(alpha = 0.7, color = "black") +
        geom_point(
            data = condition_means,
            aes(x = .data$condition, y = .data$mean),
            inherit.aes = FALSE,
            color = "black",
            size = 2
        ) +
        geom_errorbar(
            data = condition_means,
            aes(x = .data$condition, ymin = .data$mean - .data$sem, ymax = .data$mean + .data$sem),
            inherit.aes = FALSE,
            color = "grey50",
            width = 0.15,
            linewidth = 1
        ) +
        labs(
            x = NULL,
            y = "Score"
        ) +
        theme(plot.title = element_text(hjust = 0.5, face = "bold"))

    # enforce axis limits so no points fall outside highest/lowest tick marks
    y_min <- suppressWarnings(min(c(subject_means$score, condition_means$mean - condition_means$sem), na.rm = TRUE))
    y_max <- suppressWarnings(max(c(subject_means$score, condition_means$mean + condition_means$sem), na.rm = TRUE))
    if (is.finite(y_min) && is.finite(y_max) && y_min < y_max) {
        brks <- pretty(c(y_min, y_max), n = 4)
        lims <- range(brks)
        p <- p + scale_y_continuous(limits = lims, breaks = brks)
    }

    print(p)
}

plot_congruency_contrast_by_block <- function(block_summary) {
    if (nrow(block_summary) == 0) {
        return(invisible(NULL))
    }
    
    # Prepare data: wide format with congruent and incongruent as columns
    metrics <- c("block_rt_mean", "block_acc_mean", "block_ies_mean", "block_score")
    metric_labels <- c(
        block_rt_mean = "RT (s)",
        block_acc_mean = "Accuracy (%)",
        block_ies_mean = "IES (s)",
        block_score = "Score"
    )
    
    # Pivot wide to separate congruent and incongruent
    df_wide <- block_summary %>%
        dplyr::filter(!is.na(.data$block), !is.na(.data$congruent)) %>%
        dplyr::mutate(
            order = factor(.data$order, levels = c("STTS", "TSST")),
            condition = factor(.data$condition, levels = c("sham", "taVNS")),
            block = as.character(.data$block)
        ) %>%
        dplyr::select(subject, order, condition, block, congruent, dplyr::all_of(metrics)) %>%
        tidyr::pivot_wider(
            names_from = congruent,
            values_from = dplyr::all_of(metrics),
            names_sep = "__"
        )
    
    # Calculate percent change contrasts for each metric
    contrast_data <- lapply(metrics, function(metric) {
        cong_col <- paste0(metric, "__congruent")
        incong_col <- paste0(metric, "__incongruent")
        
        if (!all(c(cong_col, incong_col) %in% names(df_wide))) {
            return(NULL)
        }
        
        df_wide %>%
            dplyr::mutate(
                pct_change = ifelse(
                    is.finite(.data[[cong_col]]) & .data[[cong_col]] != 0,
                    (.data[[incong_col]] - .data[[cong_col]]) / .data[[cong_col]] * 100,
                    NA_real_
                ),
                metric = unname(metric_labels[metric])
            ) %>%
            dplyr::select(subject, order, condition, block, metric, pct_change) %>%
            dplyr::filter(!is.na(.data$pct_change))
    })
    
    contrast_data <- dplyr::bind_rows(contrast_data)
    if (nrow(contrast_data) == 0) {
        return(invisible(NULL))
    }
    
    # Create plots
    plots <- list()
    for (m in unique(contrast_data$metric)) {
        d_m <- contrast_data %>%
            dplyr::filter(.data$metric == m) %>%
            dplyr::mutate(block = factor(.data$block, ordered = TRUE))
        
        means <- d_m %>%
            dplyr::group_by(.data$order, .data$block, .data$condition) %>%
            dplyr::summarise(
                mean_value = mean(.data$pct_change, na.rm = TRUE),
                sem_value = sem(.data$pct_change),
                .groups = "drop"
            )
        
        p <- ggplot(d_m, aes(x = .data$block, y = .data$pct_change)) +
            geom_hline(yintercept = 0, linetype = "dotted", color = "grey50", linewidth = 0.75) +
            
            geom_line(aes(group = .data$subject), alpha = 0.15, color = "grey50") +
            geom_point(aes(color = .data$condition), alpha = 0.3) +
            
            geom_line(
                data = means, 
                aes(x = .data$block, y = .data$mean_value, group = 1), 
                linewidth = 1, color = "black", inherit.aes = FALSE
            ) +
            
            geom_errorbar(
                data = means,
                aes(
                    x = .data$block, ymin = .data$mean_value - .data$sem_value,
                    ymax = .data$mean_value + .data$sem_value, color = .data$condition
                ),
                inherit.aes = FALSE, width = 0.15, linewidth = 1
            ) +
            
            geom_point(
                data = means, 
                aes(x = .data$block, y = .data$mean_value, color = .data$condition), 
                inherit.aes = FALSE, size = 3
            ) +
            
            facet_wrap(
                ~ order,
                labeller = as_labeller(c(STTS = "STTS Order", TSST = "TSST Order"))
            ) +
            
            scale_color_manual(values = CONDITION_COLORS) +
            labs(
                x = "Block",
                y = paste0("Congruency Contrast (% change)\n", m)
            ) +
            theme(
                plot.title = element_text(hjust = 0.5, size = 12, face = "bold"),
                strip.text = element_text(face = "bold"),
                legend.position = "none"
            )
        
        plots[[m]] <- p
    }
    
    plots
}

save_sham_metrics_by_congruency_pdf <- function(block_summary, pdf_path, experiment_type = NULL) {
    if (nrow(block_summary) == 0) {
        return(invisible(NULL))
    }

    metrics <- c("block_rt_mean", "block_acc_mean", "block_ies_mean", "block_score")
    metric_labels <- c(
        block_rt_mean = "RT (s)",
        block_acc_mean = "Accuracy (%)",
        block_ies_mean = "IES (s)",
        block_score = "Score"
    )

    congruency_levels <- if (identical(experiment_type, "StroopSquared")) {
        c("congruent", "cue incongruent", "responses incongruent", "incongruent")
    } else {
        c("congruent", "incongruent")
    }


    df <- block_summary %>%
        dplyr::filter(
            !is.na(.data$block),
            !is.na(.data$congruent),
            .data$condition == "sham"
        ) %>%
        dplyr::mutate(
            order = factor(.data$order, levels = c("STTS", "TSST")),
            congruent = factor(.data$congruent, levels = congruency_levels)
        ) %>%
        tidyr::pivot_longer(
            cols = dplyr::all_of(metrics),
            names_to = "metric",
            values_to = "value"
        ) %>%
        dplyr::mutate(metric = dplyr::recode(.data$metric, !!!metric_labels))

    if (nrow(df) == 0) {
        return(invisible(NULL))
    }

    grDevices::pdf(pdf_path, width = 7.5/3, height = 10/4)
    on.exit(grDevices::dev.off(), add = TRUE)

    for (m in unique(df$metric)) {
        d_m <- df %>% dplyr::filter(.data$metric == m)

        subject_means <- d_m %>%
            dplyr::group_by(.data$subject, .data$congruent) %>%
            dplyr::summarise(value = mean(.data$value, na.rm = TRUE), .groups = "drop")

        means <- subject_means %>%
            dplyr::group_by(.data$congruent) %>%
            dplyr::summarise(
                mean_value = mean(.data$value, na.rm = TRUE),
                sem_value = sem(.data$value),
                .groups = "drop"
            )

        # Compute within-subject test across congruency levels
        sig_label <- NULL
        cong_levels_present <- sort(unique(subject_means$congruent))

        if (length(cong_levels_present) == 2) {
            # Paired comparison
            wide <- subject_means %>% tidyr::pivot_wider(names_from = congruent, values_from = value)
            if (ncol(wide) >= 3) {
                lvl_names <- names(wide)[-1]
                lvl1 <- as.numeric(wide[[lvl_names[1]]])
                lvl2 <- as.numeric(wide[[lvl_names[2]]])
                d <- lvl2 - lvl1
                sh <- tryCatch(stats::shapiro.test(d), error = function(e) NULL)
                if (!is.null(sh) && !is.na(sh$p.value) && sh$p.value >= 0.05) {
                    t_res <- tryCatch(stats::t.test(lvl2, lvl1, paired = TRUE), error = function(e) NULL)
                    pval <- if (!is.null(t_res)) t_res$p.value else NA_real_
                    test_name <- "paired t-test"
                } else {
                    w_res <- tryCatch(stats::wilcox.test(lvl2, lvl1, paired = TRUE, exact = FALSE), error = function(e) NULL)
                    pval <- if (!is.null(w_res)) w_res$p.value else NA_real_
                    test_name <- "wilcoxon"
                }
                if (!is.na(pval)) sig_label <- paste0(format_pval_label(pval), " (", test_name, ")")
            }
        } else if (length(cong_levels_present) > 2) {
            # Repeated measures nonparametric test
            y <- subject_means$value
            groups <- subject_means$congruent
            blocks <- subject_means$subject
            fr <- tryCatch(stats::friedman.test(y ~ groups | blocks), error = function(e) NULL)
            if (!is.null(fr)) {
                pval <- unname(fr$p.value)
                sig_label <- paste0(format_pval_label(pval), " (Friedman)")
            }
        }


        p <- ggplot(subject_means, aes(x = .data$congruent, y = .data$value, group = .data$subject)) +
            geom_line(alpha = 0.4, color = CONDITION_COLORS["sham"],, position = position_dodge(width = 0.1)) +
            geom_point(alpha = 0.6, color = CONDITION_COLORS["sham"], position = position_dodge(width = 0.1)) +
            geom_line(
                data = means,
                aes(x = .data$congruent, y = .data$mean_value),
                linewidth = 1,
                color = CONDITION_COLORS["sham"],
                inherit.aes = FALSE
            ) +
            geom_errorbar(
                data = means,
                aes(
                    x = .data$congruent,
                    ymin = .data$mean_value - .data$sem_value,
                    ymax = .data$mean_value + .data$sem_value
                ),
                inherit.aes = FALSE,
                color = CONDITION_COLORS["sham"],
                width = 0.15,
                linewidth = 1
            ) +
            geom_point(
                data = means,
                aes(x = .data$congruent, y = .data$mean_value),
                inherit.aes = FALSE,
                color = CONDITION_COLORS["sham"],
                size = 2,
                linewidth = 1   
            ) +
            labs(
                x = NULL,
                y = m
            ) +
            scale_x_discrete(drop = FALSE) +
            theme(
                plot.title = element_text(hjust = 0.5, face = "bold"),
                axis.text.x = element_text(angle = 35, hjust = 1)
            )
        # Add p-value/test annotation if present
        if (!is.null(sig_label)) {
            y_data_max <- suppressWarnings(max(c(subject_means$value, means$mean_value + means$sem_value), na.rm = TRUE))
            if (is.finite(y_data_max)) {
                p <- p +
                    labs(subtitle = sig_label)
            }
        }

        print(p)
    }
}

save_block_trajectory_plots_pdf <- function(block_summary, pdf_path) {
    if (nrow(block_summary) == 0) {
        return(invisible(NULL))
    }
    df <- block_summary %>%
        dplyr::filter(!is.na(.data$block), !is.na(.data$congruent)) %>%
        dplyr::mutate(
            order = factor(.data$order, levels = c("STTS", "TSST")),
            condition = factor(.data$condition, levels = c("sham", "taVNS")),
            block = factor(as.character(.data$block), ordered = TRUE)
        ) %>%
        dplyr::filter(.data$congruent == "incongruent") %>%
        tidyr::pivot_longer(
            cols = c("block_rt_mean", "block_acc_mean", "block_ies_mean", "block_score"),
            names_to = "metric", values_to = "value"
        ) %>%
        dplyr::mutate(metric = dplyr::recode(.data$metric,
            block_rt_mean = "RT (s)",
            block_acc_mean = "Accuracy (%)",
            block_ies_mean = "IES (s)",
            block_score = "Score"
        ))

    # Generate trajectory plots
    metrics <- unique(df$metric)
    trajectory_plots <- list()
    
    for (m in metrics) {
        d_m <- df %>% dplyr::filter(.data$metric == m)
        means <- d_m %>%
            dplyr::group_by(.data$order, .data$block, .data$condition) %>%
            dplyr::summarise(
                mean_value = mean(.data$value, na.rm = TRUE),
                sem_value = sem(.data$value), .groups = "drop"
            )
            
        p <- ggplot(d_m, aes(x = .data$block, y = .data$value)) +
            # 1. Subject lines (neutral color so they don't break, low alpha)
            geom_line(aes(group = .data$subject), alpha = 0.15, color = "grey50") +
            
            # 2. Subject points (colored by condition)
            geom_point(aes(color = .data$condition), alpha = 0.3) +
            
            # 3. Group mean line (neutral color to connect the colored blocks)
            geom_line(
                data = means, 
                aes(x = .data$block, y = .data$mean_value, group = 1), 
                linewidth = 1, color = "black", inherit.aes = FALSE
            ) +
            
            # 4. Group error bars (colored by condition)
            geom_errorbar(
                data = means,
                aes(
                    x = .data$block, ymin = .data$mean_value - .data$sem_value,
                    ymax = .data$mean_value + .data$sem_value, color = .data$condition
                ),
                inherit.aes = FALSE, width = 0.15, linewidth = 1
            ) +
            
            # 5. Group mean points (colored by condition, larger size)
            geom_point(
                data = means, 
                aes(x = .data$block, y = .data$mean_value, color = .data$condition), 
                inherit.aes = FALSE, size = 3
            ) +
            
            # THE FIX: Split into two panels by Order
            facet_wrap(
                ~ order, 
                labeller = as_labeller(c(
                    STTS = "Order: STTS", 
                    TSST = "Order: TSST"
                ))
            ) +
            
            scale_color_manual(values = CONDITION_COLORS) +
            labs(
                x = "Block",
                y = m,
                title = paste0("Incongruent Trajectory: ", m)
            ) +
            theme(
                plot.title = element_text(hjust = 0.5, size = 12, face = "bold"),
                strip.text = element_text(face = "bold", size = 9)            )
            
        trajectory_plots[[m]] <- p
    }

    # Generate contrast plots
    contrast_plots <- plot_congruency_contrast_by_block(block_summary)

    # Combine and save to PDF
    grDevices::pdf(pdf_path, width = 7.5 / 2, height = 10 / 4)
    on.exit(grDevices::dev.off(), add = TRUE)

    # Print trajectory plots
    for (p in trajectory_plots) {
        print(p)
    }

    # Print contrast plots
    if (!is.null(contrast_plots) && length(contrast_plots) > 0) {
        for (p in contrast_plots) {
            print(p)
        }
    }
}

# ---- Congruency Slope Plot ----
# RT and Accuracy on y-axis, congruency on x-axis, grouped/colored by condition.
# Thin lines = individual subjects; bold lines = group means ± SEM.

save_congruency_slope_plots_pdf <- function(block_summary, pdf_path) {
    if (nrow(block_summary) == 0) return(invisible(NULL))

    cong_order <- c("congruent", "cue incongruent", "responses incongruent", "incongruent")
    present_levels <- intersect(cong_order, unique(as.character(block_summary$congruent)))
    extra_levels <- setdiff(unique(as.character(block_summary$congruent)), cong_order)
    ordered_levels <- c(present_levels, extra_levels)

    metrics_map <- c(
        block_rt_mean  = "RT (s)",
        block_acc_mean = "Accuracy (%)",
        block_ies_mean = "IES (s)"
    )

    # Subject-level: average across blocks within subject × condition × congruency
    subj_means <- block_summary %>%
        dplyr::filter(!is.na(.data$congruent)) %>%
        dplyr::mutate(
            congruent  = factor(as.character(.data$congruent), levels = ordered_levels),
            condition  = factor(as.character(.data$condition), levels = CONDITION_LEVELS)
        ) %>%
        tidyr::pivot_longer(
            cols      = dplyr::all_of(names(metrics_map)),
            names_to  = "metric_raw",
            values_to = "value"
        ) %>%
        dplyr::mutate(metric = metrics_map[.data$metric_raw]) %>%
        dplyr::group_by(.data$subject, .data$condition, .data$congruent, .data$metric) %>%
        dplyr::summarise(mean_value = mean(.data$value, na.rm = TRUE), .groups = "drop")

    # Group-level: mean ± SEM across subjects
    group_means <- subj_means %>%
        dplyr::group_by(.data$condition, .data$congruent, .data$metric) %>%
        dplyr::summarise(
            mean_val = mean(.data$mean_value, na.rm = TRUE),
            sem_val  = sem(.data$mean_value),
            .groups  = "drop"
        )

    plot_metrics <- c("RT (s)", "Accuracy (%)", "IES (s)")

    grDevices::pdf(pdf_path, width = 7.5/3, height = 10/4 )
    on.exit(grDevices::dev.off(), add = TRUE)

    for (m in plot_metrics) {
        d_subj  <- subj_means  %>% dplyr::filter(.data$metric == m, !is.na(.data$mean_value))
        d_group <- group_means %>% dplyr::filter(.data$metric == m, !is.na(.data$mean_val))

        p <- ggplot() +
            # Subject-level lines and points
            geom_line(
                data = d_subj,
                aes(
                    x     = .data$congruent,
                    y     = .data$mean_value,
                    group = interaction(.data$subject, .data$condition),
                    color = .data$condition
                ),
                alpha     = 0.18
            ) +
            # Group-level lines, points, and error bars
            geom_line(
                data = d_group,
                aes(
                    x     = .data$congruent,
                    y     = .data$mean_val,
                    group = .data$condition,
                    color = .data$condition
                ),
            ) +
            geom_errorbar(
                data = d_group,
                aes(
                    x     = .data$congruent,
                    ymin  = .data$mean_val - .data$sem_val,
                    ymax  = .data$mean_val + .data$sem_val,
                    color = .data$condition,

                ),
                width = 0.15
            ) +
            geom_point(
                data = d_group,
                aes(x = .data$congruent, y = .data$mean_val, color = .data$condition),
            ) +
            scale_color_manual(values = CONDITION_COLORS, name = "Condition") +
            labs(x = NULL, y = m)
        print(p)
    }
}

# ---- Main Execution ----

day_dir <- prep_day_dir()
trial_tables_dir <- resolve_trial_tables_dir(NULL)
if (is.na(trial_tables_dir) || !dir.exists(trial_tables_dir)) {
    stop("No trial_tables directory found. Run export-trial-table first or pass trial_tables_dir.")
}

message("Using outputs from ", day_dir)

for (exp in EXPERIMENTS) {
    raw <- load_trial_table_data(trial_tables_dir, exp)
    if (nrow(raw) == 0) {
        message("No trial table for ", exp)
        next
    }

    # 1. Base Formatting & Trimming
    data <- prepare_data(raw, exp)

    # 2. Gather Subject Exclusions (Manual + Low Accuracy threshold)
    exp_exclusions <- EXCLUDE_SUBJECTS_BY_EXPERIMENT[[exp]]
    if (is.null(exp_exclusions)) exp_exclusions <- character(0)
    all_exclusions <- unique(as.character(c(EXCLUDE_SUBJECTS, exp_exclusions)))
    
    if (length(all_exclusions)) {
        message("Manual exclusions for ", exp, ": ", paste(all_exclusions, collapse = ", "))
    }
    
    # Temporarily compute blocks to find low accuracy subjects
    temp_blocks <- summarise_block_level(data %>% filter(!subject %in% all_exclusions))
    temp_inc_acc <- temp_blocks %>%
        dplyr::filter(.data$congruent != "congruent") %>%
        dplyr::group_by(.data$subject) %>%
        dplyr::summarise(avg_inc_acc = min(.data$block_acc_mean * 100, na.rm = TRUE), .groups = "drop")
        
    low_acc_subjects <- temp_inc_acc %>%
        dplyr::filter(.data$avg_inc_acc < 60) %>%
        dplyr::pull(.data$subject) %>%
        as.character()
        
    if (length(low_acc_subjects)) {
        message("Excluding subjects (<60% incongruent accuracy) for ", exp, ": ", paste(low_acc_subjects, collapse = ", "))
        all_exclusions <- unique(c(all_exclusions, low_acc_subjects))
    }

    # 3. Filter the trial-level dataset
    data_filtered <- data %>% dplyr::filter(!subject %in% all_exclusions)
    data_filtered <- limit_subject_subset(data_filtered, ANALYSIS_PARTICIPANT_LIMIT)
    
    # 4. Generate Trial-Level Mixed Models
    message("Running Trial-Level Mixed Models for ", exp, "...")
    run_trial_level_models(
        df = data_filtered, 
        out_path = file.path(day_dir, sprintf("%s_TrialLevel_MixedModels.txt", exp))
    )

    # 5. Generate Block-Level Summaries & Paired Testing
    block_summary <- summarise_block_level(data_filtered) %>%
        dplyr::mutate(block_acc_mean = block_acc_mean * 100)
    
    if (nrow(block_summary) == 0) {
        message("No valid block summary data remaining for ", exp)
        next
    }

    #Run Block-Level Mixed Models
    message("Running Block-Level Mixed Models for ", exp, "...")
    run_block_level_models(
        block_summary = block_summary, 
        out_path = file.path(day_dir, sprintf("%s_BlockLevel_MixedModels.txt", exp))
    )

    # Aggregate Contrasts
    diffs <- compute_percent_change_contrasts(block_summary)
    cond_means <- subject_condition_means_for_contrasts(diffs)
    cond_tests <- run_paired_tests(cond_means)
    
    trialtype_means <- subject_trialtype_means_for_contrasts(diffs)

    trans_deltas <- compute_transition_deltas_contrasts(diffs)
    trans_means <- subject_transition_means_for_metrics(trans_deltas)
    trans_tests <- run_paired_tests(trans_means)

    # CSV Exports
    export_tables <- list(
    BlockSummary = block_summary,
    BlockContrasts = diffs,
    ParticipantContrasts = trialtype_means,
    TrialAudit = data %>%
        mutate(
            subject_included_in_analysis =
                subject %in% data_filtered$subject
        )
    )

    for (table_name in names(export_tables)) {
        readr::write_csv(
            export_tables[[table_name]],
            file.path(
                day_dir,
                paste0(exp, "_", table_name, ".csv")
            )
        )
    }
    contrasts_csv <- file.path(day_dir, sprintf("%s_PairedMeans_Contrasts.csv", exp))
    transitions_csv <- file.path(day_dir, sprintf("%s_TransitionDeltas_Contrasts.csv", exp))

    cong_condition_summary <- cond_means %>%
        dplyr::group_by(metric, condition) %>%
        dplyr::summarise(
            n_subjects = dplyr::n_distinct(subject),
            mean = mean(mean_value, na.rm = TRUE),
            sem = sem(mean_value),
            .groups = "drop"
        )
        
    trans_condition_summary <- trans_means %>%
        dplyr::group_by(metric, condition) %>%
        dplyr::summarise(
            n_subjects = dplyr::n_distinct(subject),
            mean = mean(mean_value, na.rm = TRUE),
            sem = sem(mean_value),
            .groups = "drop"
        )

        readr::write_csv(trans_condition_summary, transitions_csv)
        readr::write_csv(cong_condition_summary, contrasts_csv)

        if (nrow(cond_tests)) {
            readr::write_csv(cond_tests, file.path(day_dir, sprintf("%s_PairedTests_Contrasts.csv", exp)))
        }
        if (nrow(trans_tests)) {
            readr::write_csv(trans_tests, file.path(day_dir, sprintf("%s_PairedTests_Transitions.csv", exp)))
        }

        save_congruency_contrast_by_condition_pdf(
            cond_means,
            file.path(day_dir, sprintf("%s_CongruencyContrast_ByCondition.pdf", exp)),
            tests_df = cond_tests
        )


        save_sham_metrics_by_congruency_pdf(
            block_summary,
            file.path(day_dir, sprintf("%s_ShamMetrics_ByCongruency.pdf", exp)),
            exp
        )

        save_score_by_condition_pdf(
            block_summary,
            file.path(day_dir, sprintf("%s_Score_ByCondition.pdf", exp))
        )

        save_paired_plots_by_condition(
            trans_means,
            paste0("Transition Deltas by Condition (", exp, ")"),
            file.path(day_dir, sprintf("%s_TransitionDeltas_PairedPlots.pdf", exp)),
            tests_df = trans_tests
        )

        save_block_trajectory_plots_pdf(
            block_summary,
            file.path(day_dir, sprintf("%s_BlockTrajectories.pdf", exp))
        )

        save_congruency_slope_plots_pdf(
            block_summary,
            file.path(day_dir, sprintf("%s_CongruencySlope_ByCondition.pdf", exp))
        )
}
