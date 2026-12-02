suppressPackageStartupMessages({
	library(dplyr)
	library(tidyr)
	library(tibble)
	library(ggplot2)
	library(readr)
})

OUTPUT_DIR <- "/Users/elise/Library/CloudStorage/OneDrive-TheUniversityofColoradoDenver/Desktop/paired-tavns-analysis/analyzed-data"
EXPERIMENTS <- c("SCWT", "StroopSquared")
CONDITION_LEVELS <- c("sham", "taVNS")
CONDITION_COLORS <- c(sham = "#858585", taVNS = "#6666ff")
LOCK_COLUMNS <- c(flash = "flash_idx", cue = "cue_idx", response = "response_idx")
LOCK_LABELS <- c(flash = "Flash", cue = "Cue", response = "Response")
DEFAULT_WINDOW_PRE_SEC <- 2
DEFAULT_WINDOW_POST_SEC <- 4

safe_sem <- function(x) {
	x <- x[is.finite(x)]
	if (length(x) <= 1) {
		return(NA_real_)
	}
	stats::sd(x) / sqrt(length(x))
}

safe_name <- function(x) {
	x <- as.character(x)
	gsub("[^A-Za-z0-9_-]", "_", x)
}

prep_day_dir <- function(output_dir = OUTPUT_DIR) {
	dirs <- list.dirs(output_dir, recursive = FALSE, full.names = TRUE)
	dated <- dirs[grepl("^\\d{8}$", basename(dirs))]
	if (!length(dated)) {
		stop("No dated analyzed-data folder found under: ", output_dir)
	}
	dated[order(basename(dated), decreasing = TRUE)][1]
}

find_latest_trial_tables_dir <- function(output_dir = OUTPUT_DIR) {
	dirs <- list.dirs(output_dir, recursive = FALSE, full.names = TRUE)
	dated <- dirs[grepl("^\\d{8}$", basename(dirs))]
	candidates <- file.path(dated, "trial_tables")
	existing <- candidates[dir.exists(candidates)]
	if (!length(existing)) {
		stop("No trial_tables directory found under any dated folder in: ", output_dir)
	}
	existing[order(basename(dirname(existing)), decreasing = TRUE)][1]
}

list_trial_table_files <- function(trial_tables_dir, experiments = EXPERIMENTS) {
	files <- lapply(experiments, function(exp) {
		candidates <- c(
			file.path(trial_tables_dir, sprintf("trial_table_%s.csv", exp)),
			file.path(trial_tables_dir, sprintf("trial_table_%s.csv", safe_name(exp)))
		)
		existing <- candidates[file.exists(candidates)]
		if (!length(existing)) {
			return(NULL)
		}
		existing[[1]]
	})
	Filter(Negate(is.null), files)
}

read_trial_table <- function(file_path) {
	df <- readr::read_csv(file_path, show_col_types = FALSE, progress = FALSE)
	if (!"subject" %in% names(df)) {
		if ("id" %in% names(df)) {
			df$subject <- as.character(df$id)
		} else {
			df$subject <- NA_character_
		}
	}
	if (!"block_path" %in% names(df) && "path" %in% names(df)) {
		df$block_path <- as.character(df$path)
	}
	if (!"trial" %in% names(df) && "trial_number" %in% names(df)) {
		df$trial <- df$trial_number
	}

	int_cols <- intersect(names(df), c("trial", "flash_idx", "cue_idx", "response_idx"))
	for (col in int_cols) {
		df[[col]] <- suppressWarnings(as.integer(df[[col]]))
	}

	if ("condition" %in% names(df)) {
		df$condition <- factor(as.character(df$condition), levels = CONDITION_LEVELS)
	}
	if ("order" %in% names(df)) {
		df$order <- factor(as.character(df$order), levels = c("STTS", "TSST"))
	}
	if (!"experiment" %in% names(df)) {
		df$experiment <- NA_character_
	}
	if (!"block" %in% names(df)) {
		df$block <- NA_character_
	}
	df
}

extract_date_token <- function(path) {
	m <- regexpr("\\d{8}", path, perl = TRUE)
	if (m[1] == -1) {
		return(NA_character_)
	}
	regmatches(path, m)[[1]]
}

find_latest_timeseries_by_trial_dir <- function(search_root = OUTPUT_DIR) {
	all_dirs <- list.dirs(search_root, recursive = TRUE, full.names = TRUE)
	candidates <- all_dirs[basename(all_dirs) == "timeseries_by_trial"]
	if (!length(candidates)) {
		stop("No timeseries_by_trial directory found under: ", search_root)
	}

	date_tokens <- vapply(candidates, extract_date_token, character(1))
	date_nums <- suppressWarnings(as.integer(date_tokens))
	date_nums[is.na(date_nums)] <- -Inf

	candidates[order(date_nums, decreasing = TRUE)][1]
}

list_trial_timeseries_files <- function(trial_timeseries_dir) {
	files <- list.files(trial_timeseries_dir, pattern = "_timeseriesByTrial\\.csv$", recursive = TRUE, full.names = TRUE)
	if (!length(files)) {
		return(list())
	}

	file_info <- tibble(file_path = files) %>%
		mutate(
			experiment = basename(dirname(dirname(.data$file_path))),
			event_lock = basename(dirname(.data$file_path)),
			signal_type = sub("_timeseriesByTrial\\.csv$", "", basename(.data$file_path))
		)

	split(file_info, interaction(file_info$experiment, file_info$event_lock, drop = TRUE))
}

read_trial_timeseries <- function(file_path) {
	# First read with default settings to detect columns
	df_preview <- readr::read_csv(file_path, show_col_types = FALSE, progress = FALSE, n_max = 0)
	
	# Identify time columns
	time_cols <- names(df_preview)[grepl("^t_[mp]", names(df_preview))]
	if (!length(time_cols)) {
		stop("No time columns found in trial timecourse file: ", file_path)
	}
	
	# Create col_types specification: time columns as numeric, others as default
	col_spec <- readr::cols(.default = readr::col_guess())
	for (col in time_cols) {
		col_spec[[col]] <- readr::col_double()
	}
	
	# Read with explicit column types
	df <- readr::read_csv(file_path, col_types = col_spec, progress = FALSE)
	
	condition_col <- if ("condition_base" %in% names(df)) "condition_base" else if ("condition" %in% names(df)) "condition" else NULL
	if (is.null(condition_col)) {
		stop("Missing condition column in trial timecourse file: ", file_path)
	}

	meta_cols <- intersect(names(df), c("id", "order", "datetime", "condition", "condition_base", "experiment", "block", "trial", "event", "signal_type", "rt"))
	
	# Get time columns again (now they should be numeric)
	time_cols <- names(df)[grepl("^t_[mp]", names(df))]

	df <- df %>%
		mutate(
			across(
				dplyr::all_of(time_cols),
				~ suppressWarnings(as.numeric(as.character(.x)))
			)
		)

	long <- df %>%
		mutate(condition_arm = factor(as.character(.data[[condition_col]]), levels = CONDITION_LEVELS)) %>%
		pivot_longer(
			cols = dplyr::all_of(time_cols),
			names_to = "time_label",
			values_to = "value",
			values_transform = list(value = ~ suppressWarnings(as.numeric(as.character(.x))))
		) %>%
		mutate(
			time = dplyr::case_when(
				grepl("^t_m", .data$time_label) ~ -as.numeric(sub("^t_m", "", .data$time_label)),
				grepl("^t_p", .data$time_label) ~ as.numeric(sub("^t_p", "", .data$time_label)),
				TRUE ~ as.numeric(NA)
			),
			value = suppressWarnings(as.numeric(.data$value))
		) %>%
		filter(!is.na(.data$time), !is.na(.data$value))

	# Collapse duplicates and average across trials/blocks/participants in stages.
	trial_level <- long %>%
		group_by(.data$id, .data$condition_arm, .data$experiment, .data$block, .data$trial, .data$event, .data$signal_type, .data$time) %>%
		summarise(trial_value = mean(.data$value, na.rm = TRUE), .groups = "drop")

	participant_level <- trial_level %>%
		group_by(.data$condition_arm, .data$experiment, .data$event, .data$signal_type, .data$time, .data$id) %>%
		summarise(participant_value = mean(.data$trial_value, na.rm = TRUE), .groups = "drop")

	condition_level <- participant_level %>%
		group_by(.data$condition_arm, .data$experiment, .data$event, .data$signal_type, .data$time) %>%
		summarise(
			mean_value = mean(.data$participant_value, na.rm = TRUE),
			sem_value = safe_sem(.data$participant_value),
			n_subjects = dplyr::n_distinct(.data$id),
			.groups = "drop"
		)

	condition_level
}

plot_signal_page <- function(condition_df, experiment_name, event_lock_name, signal_name) {
	if (nrow(condition_df) == 0) {
		return(NULL)
	}

	ggplot(condition_df, aes(x = .data$time, y = .data$mean_value, color = .data$condition_arm, fill = .data$condition_arm)) +
		geom_ribbon(aes(ymin = .data$mean_value - .data$sem_value, ymax = .data$mean_value + .data$sem_value), alpha = 0.18, color = NA) +
		geom_line(linewidth = 0.85) +
		scale_color_manual(values = CONDITION_COLORS, drop = FALSE) +
		scale_fill_manual(values = CONDITION_COLORS, drop = FALSE) +
		labs(
			title = paste(experiment_name, event_lock_name, signal_name),
			x = "Time from event (s)",
			y = "Percent change from pre-event baseline",
			color = "Condition",
			fill = "Condition"
		) +
		theme_minimal() +
		theme(legend.position = "top")
}

write_event_pdf <- function(experiment_name, event_lock_name, files, out_dir) {
	if (!length(files)) {
		return(invisible(NULL))
	}

	event_dir <- file.path(out_dir, safe_name(experiment_name))
	dir.create(event_dir, recursive = TRUE, showWarnings = FALSE)
	pdf_path <- file.path(event_dir, sprintf("%s_%s_physio_timecourses.pdf", safe_name(experiment_name), safe_name(event_lock_name)))
	grDevices::pdf(pdf_path, width = 10, height = 6)
	on.exit(grDevices::dev.off(), add = TRUE)

	for (file_path in files) {
		trial_df <- read_trial_timeseries(file_path)
		p <- plot_signal_page(trial_df, experiment_name, event_lock_name, unique(as.character(trial_df$signal_type))[1])
		if (!is.null(p)) print(p)
	}

	invisible(pdf_path)
}

load_raw_block_csv <- function(block_path, block_name, cache_env) {
	if (is.na(block_path) || !nzchar(block_path)) {
		return(NULL)
	}

	raw_path <- file.path(block_path, sprintf("%s_tsData.csv", block_name))
	if (!file.exists(raw_path)) {
		candidates <- list.files(block_path, pattern = "_tsData\\.csv$", full.names = TRUE)
		raw_path <- if (length(candidates)) candidates[[1]] else NA_character_
	}
	if (is.na(raw_path) || !file.exists(raw_path)) {
		warning("Missing raw timeseries file for block: ", block_path)
		return(NULL)
	}

	if (exists(raw_path, envir = cache_env, inherits = FALSE)) {
		return(get(raw_path, envir = cache_env, inherits = FALSE))
	}

	raw_df <- readr::read_csv(raw_path, show_col_types = FALSE, progress = FALSE)
	if ("Timestamp" %in% names(raw_df) && !"Timestamps" %in% names(raw_df)) {
		raw_df <- dplyr::rename(raw_df, Timestamps = .data$Timestamp)
	}
	if (!"Timestamps" %in% names(raw_df)) {
		stop("Raw timeseries file is missing a Timestamps column: ", raw_path)
	}

	raw_df <- raw_df %>%
		mutate(Timestamps = suppressWarnings(as.numeric(.data$Timestamps)))

	assign(raw_path, raw_df, envir = cache_env)
	raw_df
}

detect_signal_columns <- function(raw_df) {
	meta_cols <- c("Timestamps", "Timestamp", "Event", "nSeq", "index", "sample", "time")
	signal_cols <- setdiff(names(raw_df), meta_cols)
	signal_cols <- signal_cols[vapply(raw_df[signal_cols], function(x) is.numeric(x) || is.integer(x), logical(1))]
	signal_cols
}

extract_epochs_for_trial <- function(raw_df, trial_row, signal_cols, window_pre_sec, window_post_sec) {
	out <- vector("list", length(LOCK_COLUMNS))
	idx <- 0

	for (lock_name in names(LOCK_COLUMNS)) {
		idx_col <- LOCK_COLUMNS[[lock_name]]
		if (!idx_col %in% names(trial_row)) {
			next
		}
		event_idx <- trial_row[[idx_col]]
		if (length(event_idx) == 0 || is.null(event_idx) || all(is.na(event_idx))) {
			next
		}
		event_idx <- event_idx[[1]]

		event_idx <- as.integer(event_idx)
		if (is.na(event_idx) || event_idx < 1 || event_idx > nrow(raw_df)) {
			next
		}

		event_time <- raw_df$Timestamps[[event_idx]]
		if (!is.finite(event_time)) {
			next
		}

		keep <- raw_df$Timestamps >= (event_time - window_pre_sec) & raw_df$Timestamps <= (event_time + window_post_sec)
		keep[is.na(keep)] <- FALSE
		if (!any(keep)) {
			next
		}

		baseline_keep <- raw_df$Timestamps < event_time & raw_df$Timestamps >= (event_time - window_pre_sec)
		baseline_keep[is.na(baseline_keep)] <- FALSE
		baseline_df <- raw_df[baseline_keep, signal_cols, drop = FALSE]
		baseline_values <- if (nrow(baseline_df) > 0) {
			baseline_values <- vapply(baseline_df, function(x) mean(as.numeric(x), na.rm = TRUE), numeric(1))
			baseline_values[!is.finite(baseline_values)] <- NA_real_
			baseline_values
		} else {
			setNames(rep(NA_real_, length(signal_cols)), signal_cols)
		}

		epoch_df <- raw_df[keep, c("Timestamps", signal_cols), drop = FALSE] %>%
			mutate(
				time_sec = round(.data$Timestamps - event_time, 3),
				subject = as.character(trial_row$subject),
				order = as.character(trial_row$order),
				condition = as.character(trial_row$condition),
				experiment = as.character(trial_row$experiment),
				block = as.character(trial_row$block),
				trial = suppressWarnings(as.integer(trial_row$trial)),
				event_lock = lock_name,
				event_index = event_idx,
				event_time = event_time,
				block_path = as.character(trial_row$block_path)
			) %>%
			pivot_longer(
				cols = dplyr::all_of(signal_cols),
				names_to = "signal_type",
				values_to = "value"
			) %>%
			mutate(
				baseline_value = baseline_values[.data$signal_type],
				percent_change = dplyr::if_else(
					is.finite(.data$baseline_value) & .data$baseline_value != 0,
					(.data$value - .data$baseline_value) / .data$baseline_value * 100,
					NA_real_
				)
			)

		idx <- idx + 1
		out[[idx]] <- epoch_df
	}

	out <- out[seq_len(idx)]
	if (!length(out)) {
		return(tibble())
	}
	bind_rows(out)
}

build_epoch_table <- function(trial_df, window_pre_sec = DEFAULT_WINDOW_PRE_SEC, window_post_sec = DEFAULT_WINDOW_POST_SEC) {
	if (nrow(trial_df) == 0) {
		return(tibble())
	}

	trial_df <- trial_df %>%
		filter(!is.na(.data$block_path), !is.na(.data$trial))

	if (nrow(trial_df) == 0) {
		return(tibble())
	}

	raw_cache <- new.env(parent = emptyenv())
	out <- vector("list", nrow(trial_df))

	for (i in seq_len(nrow(trial_df))) {
		trial_row <- trial_df[i, , drop = FALSE]
		block_path <- as.character(trial_row$block_path)
		block_name <- basename(block_path)
		raw_df <- load_raw_block_csv(block_path, block_name, raw_cache)
		if (is.null(raw_df) || nrow(raw_df) == 0) {
			next
		}

		signal_cols <- detect_signal_columns(raw_df)
		if (!length(signal_cols)) {
			next
		}

		epoch <- extract_epochs_for_trial(raw_df, trial_row, signal_cols, window_pre_sec, window_post_sec)
		if (nrow(epoch) == 0) {
			next
		}
		out[[i]] <- epoch
	}

	out <- Filter(Negate(is.null), out)
	if (!length(out)) {
		return(tibble())
	}

	bind_rows(out) %>%
		mutate(
			condition = factor(.data$condition, levels = CONDITION_LEVELS),
			order = factor(.data$order, levels = c("STTS", "TSST"))
		)
}

summarise_epoch_hierarchy <- function(epoch_df) {
	if (nrow(epoch_df) == 0) {
		return(list(
			trial = tibble(),
			block = tibble(),
			participant = tibble(),
			condition = tibble(),
			delta = tibble()
		))
	}

	trial_level <- epoch_df %>%
		group_by(.data$experiment, .data$condition, .data$subject, .data$order, .data$block, .data$trial, .data$event_lock, .data$signal_type, .data$time_sec) %>%
		summarise(trial_value = mean(.data$percent_change, na.rm = TRUE), .groups = "drop")

	block_level <- trial_level %>%
		group_by(.data$experiment, .data$condition, .data$subject, .data$order, .data$block, .data$event_lock, .data$signal_type, .data$time_sec) %>%
		summarise(block_value = mean(.data$trial_value, na.rm = TRUE), .groups = "drop")

	participant_level <- block_level %>%
		group_by(.data$experiment, .data$condition, .data$subject, .data$event_lock, .data$signal_type, .data$time_sec) %>%
		summarise(participant_value = mean(.data$block_value, na.rm = TRUE), .groups = "drop")

	condition_level <- participant_level %>%
		group_by(.data$experiment, .data$condition, .data$event_lock, .data$signal_type, .data$time_sec) %>%
		summarise(
			mean_value = mean(.data$participant_value, na.rm = TRUE),
			sem_value = safe_sem(.data$participant_value),
			n_subjects = dplyr::n_distinct(.data$subject),
			.groups = "drop"
		)

	delta_level <- condition_level %>%
		select(.data$experiment, .data$event_lock, .data$signal_type, .data$time_sec, .data$condition, .data$mean_value) %>%
		pivot_wider(names_from = .data$condition, values_from = .data$mean_value) %>%
		mutate(delta_tavns_minus_sham = .data$taVNS - .data$sham)

	list(
		trial = trial_level,
		block = block_level,
		participant = participant_level,
		condition = condition_level,
		delta = delta_level
	)
}

plot_condition_timecourses <- function(condition_df, experiment_name) {
	if (nrow(condition_df) == 0) {
		return(NULL)
	}

	ggplot(condition_df, aes(x = .data$time_sec, y = .data$mean_value, color = .data$condition, fill = .data$condition)) +
		geom_ribbon(aes(ymin = .data$mean_value - .data$sem_value, ymax = .data$mean_value + .data$sem_value), alpha = 0.15, color = NA) +
		geom_line(linewidth = 0.8) +
		scale_color_manual(values = CONDITION_COLORS, drop = FALSE) +
		scale_fill_manual(values = CONDITION_COLORS, drop = FALSE) +
		labs(
			x = "Time (s)",
			y = .data$signal_type,
			color = "Condition",
			fill = "Condition"
		) +
		theme_minimal() +
		theme(legend.position = "top")
}

plot_delta_timecourses <- function(delta_df, experiment_name) {
	if (nrow(delta_df) == 0) {
		return(NULL)
	}

	ggplot(delta_df, aes(x = .data$time_sec, y = .data$delta_tavns_minus_sham)) +
		geom_hline(yintercept = 0, color = "grey50", linewidth = 0.4) +
		geom_line(color = "#333333", linewidth = 0.8) +
		labs(
			title = paste0("taVNS minus sham: ", experiment_name),
			x = "Time (s)",
			y = .data$signal_type
		) +
		theme_minimal()
}

write_experiment_outputs <- function(experiment_name, trial_df, out_dir, window_pre_sec, window_post_sec) {
	message("Processing physiological timecourses for ", experiment_name)
	epoch_df <- build_epoch_table(trial_df, window_pre_sec = window_pre_sec, window_post_sec = window_post_sec)
	if (nrow(epoch_df) == 0) {
		warning("No epochs extracted for ", experiment_name)
		return(invisible(NULL))
	}

	summaries <- summarise_epoch_hierarchy(epoch_df)
	exp_out_dir <- file.path(out_dir, safe_name(experiment_name), "physio_timeseries")
	dir.create(exp_out_dir, recursive = TRUE, showWarnings = FALSE)

	# readr::write_csv(epoch_df, file.path(exp_out_dir, sprintf("%s_physio_epochs_long.csv", safe_name(experiment_name))))
	# readr::write_csv(summaries$trial, file.path(exp_out_dir, sprintf("%s_physio_trial_level.csv", safe_name(experiment_name))))
	# readr::write_csv(summaries$block, file.path(exp_out_dir, sprintf("%s_physio_block_level.csv", safe_name(experiment_name))))
	# readr::write_csv(summaries$participant, file.path(exp_out_dir, sprintf("%s_physio_participant_level.csv", safe_name(experiment_name))))
	# readr::write_csv(summaries$condition, file.path(exp_out_dir, sprintf("%s_physio_condition_level.csv", safe_name(experiment_name))))
	# readr::write_csv(summaries$delta, file.path(exp_out_dir, sprintf("%s_physio_condition_delta.csv", safe_name(experiment_name))))

	for (event_lock_name in sort(unique(as.character(summaries$condition$event_lock)))) {
		cond_lock <- summaries$condition %>% filter(.data$event_lock == event_lock_name)
		delta_lock <- summaries$delta %>% filter(.data$event_lock == event_lock_name)
		signal_types <- sort(unique(as.character(cond_lock$signal_type)))
		if (!length(signal_types)) {
			next
		}

		pdf_path <- file.path(exp_out_dir, sprintf("%s_%s_physio_timecourses.pdf", safe_name(experiment_name), safe_name(event_lock_name)))
		grDevices::pdf(pdf_path, width = 10, height = 6)

		for (signal_name in signal_types) {
			cond_sig <- cond_lock %>% filter(.data$signal_type == signal_name)
			delta_sig <- delta_lock %>% filter(.data$signal_type == signal_name)
			p1 <- plot_condition_timecourses(cond_sig, paste(experiment_name, event_lock_name, signal_name))
			if (!is.null(p1)) print(p1)
			p2 <- plot_delta_timecourses(delta_sig, paste(experiment_name, event_lock_name, signal_name))
			if (!is.null(p2)) print(p2)
		}
		grDevices::dev.off()
	}

	invisible(list(
		epochs = epoch_df,
		summaries = summaries,
		out_dir = exp_out_dir
	))
}

run_physio_timeseries_pipeline <- function(output_dir = OUTPUT_DIR, trial_tables_dir = NULL, experiments = EXPERIMENTS, window_pre_sec = DEFAULT_WINDOW_PRE_SEC, window_post_sec = DEFAULT_WINDOW_POST_SEC) {
	search_root <- if (!is.null(trial_tables_dir) && nzchar(trial_tables_dir)) dirname(trial_tables_dir) else output_dir
	trial_ts_dir <- find_latest_timeseries_by_trial_dir(search_root)
	message("Using trial timeseries tables from: ", trial_ts_dir)

	file_groups <- list_trial_timeseries_files(trial_ts_dir)
	if (!length(file_groups)) {
		stop("No trial timeseries CSVs found in: ", trial_ts_dir)
	}

	# Convert grouped list back to a flat structure and write one PDF per experiment/event.
	group_index <- list.files(trial_ts_dir, recursive = TRUE, full.names = TRUE)
	group_index <- group_index[grepl("_timeseriesByTrial\\.csv$", group_index)]
	group_df <- tibble(file_path = group_index) %>%
		mutate(
			experiment = basename(dirname(dirname(.data$file_path))),
			event_lock = basename(dirname(.data$file_path))
		)

	out_dir <- file.path(dirname(trial_ts_dir), "physio_plots")
	dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

	results <- list()
	for (exp in sort(unique(group_df$experiment))) {
		for (ev in sort(unique(group_df$event_lock[group_df$experiment == exp]))) {
			files <- group_df$file_path[group_df$experiment == exp & group_df$event_lock == ev]
			message("Plotting ", exp, " / ", ev, " (", length(files), " signals)")
			results[[paste(exp, ev, sep = "__")]] <- write_event_pdf(exp, ev, files, out_dir)
		}
	}

	invisible(results)
}

parse_arg_value <- function(prefix, default = NULL) {
	args <- commandArgs(trailingOnly = TRUE)
	hit <- args[startsWith(args, prefix)]
	if (!length(hit)) {
		return(default)
	}
	sub(prefix, "", hit[[1]], fixed = TRUE)
}

main <- function() {
	output_dir <- parse_arg_value("--output-dir=", OUTPUT_DIR)
	trial_tables_dir <- parse_arg_value("--trial-tables-dir=", NULL)
	window_pre_sec <- as.numeric(parse_arg_value("--window-pre=", DEFAULT_WINDOW_PRE_SEC))
	window_post_sec <- as.numeric(parse_arg_value("--window-post=", DEFAULT_WINDOW_POST_SEC))

	run_physio_timeseries_pipeline(
		output_dir = output_dir,
		trial_tables_dir = trial_tables_dir,
		window_pre_sec = window_pre_sec,
		window_post_sec = window_post_sec
	)
}

if (isTRUE(getOption("physio.timeseries.autorun", TRUE))) {
	main()
}
