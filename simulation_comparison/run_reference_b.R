# Evaluate the authors' original TMLE-B estimator bodies on saved R datasets.
# No simulation datasets are generated or overwritten here.
args <- commandArgs(trailingOnly=TRUE)
repetitions <- if (length(args)) as.integer(args[1]) else 1000L
output_dir <- if (length(args) >= 2) args[2] else "simulation_comparison/results/tmle_b"
requested <- if (length(args) >= 3) args[3] else "all"
if (is.na(repetitions) || repetitions < 2 || repetitions > 1000) stop("Use 2 to 1000 replications.")
scripts <- c(
  correct="MNAR3_monotone_simulation_tudy/tmle.R",
  misspecified_outcome="MNAR3_monotone_simulation_tudy/misspecify/tmle_mis_out.R",
  misspecified_exposure="MNAR3_monotone_simulation_tudy/misspecify/tmle_mis_ipw.R"
)
if (!requested %in% c("all", names(scripts))) stop("Unknown reference specification.")
data_files <- file.path(output_dir, sprintf("data/rep_%04d.csv.gz", seq_len(repetitions)))
if (any(!file.exists(data_files))) stop("Saved R datasets are missing; no data are regenerated.")
.libPaths(c("simulation_comparison/r_library", .libPaths()))
if (!requireNamespace("glm2", quietly=TRUE)) stop("Install glm2 before running the reference.")
glm2 <- glm2::glm2
backend <- paste("glm2", packageVersion("glm2"))
writeLines(c(paste("R:", R.version.string), paste("Outcome backend:", backend),
             "Original TMLE-B estimator bodies on saved R datasets; no generation."),
           file.path(output_dir, "r_backend.txt"))
reference_file <- file.path(output_dir, "r_estimates.csv")
previous <- if (file.exists(reference_file)) read.csv(reference_file) else NULL
started <- proc.time()[["elapsed"]]
for (scenario in names(scripts)) {
  if (requested != "all" && requested != scenario) next
  checkpoint <- file.path(output_dir, paste0("r_estimates_", scenario, ".csv"))
  results <- if (file.exists(checkpoint)) read.csv(checkpoint) else if (!is.null(previous)) {
    previous[previous$scenario == scenario, ]
  } else NULL
  lines <- readLines(scripts[[scenario]], warn=FALSE)
  first <- grep("^myfunc = function", lines)
  last <- grep("^test = foreach", lines) - 1L
  body <- lines[first:last]
  body <- body[!grepl("library\\(|setDTthreads", body)]
  body <- body[!grepl('source("datagen.R")', body, fixed=TRUE)]
  body <- gsub("df <- datagen(N)",
               "df <- read.csv(gzfile(file.path(output_dir, sprintf('data/rep_%04d.csv.gz', m))))",
               body, fixed=TRUE)
  eval(parse(text=body))
  completed <- if (is.null(results)) integer() else results$replication
  pending <- setdiff(seq_len(repetitions), completed)
  if (length(pending)) {
    batches <- split(pending, ceiling(seq_along(pending) / 100))
    for (batch in batches) {
      batch_results <- lapply(batch, function(m) {
        result <- tryCatch(list(estimate=myfunc(m), error=""),
                           error=function(e) list(estimate=NA_real_, error=conditionMessage(e)))
        data.frame(scenario=scenario, replication=m, r_estimate=result$estimate, r_error=result$error)
      })
      results <- rbind(results, do.call(rbind, batch_results))
      write.csv(results, checkpoint, row.names=FALSE)
      cat(scenario, max(batch), "completed; elapsed", proc.time()[["elapsed"]] - started, "seconds\n")
      flush.console()
    }
  } else if (!file.exists(checkpoint)) {
    write.csv(results, checkpoint, row.names=FALSE)
  }
}
if (requested == "all") {
  tables <- lapply(names(scripts), function(label) {
    read.csv(file.path(output_dir, paste0("r_estimates_", label, ".csv")))
  })
  all_results <- do.call(rbind, tables)
  all_results <- all_results[all_results$replication <= repetitions, ]
  write.csv(all_results, reference_file, row.names=FALSE)
  analysis_rows <- lapply(names(scripts), function(label) {
    values <- all_results$r_estimate[all_results$scenario == label]
    bias <- mean(values) - 0.2875733
    empirical_se <- sqrt(var(values))
    data.frame(scenario=label, replications=length(values), mean=mean(values),
               bias_x100=100*bias, empirical_se_x100=100*empirical_se,
               standardized_bias_x100=100*bias/empirical_se,
               mse_x100=100*(bias^2 + empirical_se^2))
  })
  write.csv(do.call(rbind, analysis_rows), file.path(output_dir, "r_analysis.csv"), row.names=FALSE)
  if (any(!is.finite(all_results$r_estimate))) stop("R failures recorded in r_estimates.csv.")
}
writeLines(as.character(proc.time()[["elapsed"]] - started),
           file.path(output_dir, paste0("r_elapsed_seconds_", requested, ".txt")))
cat("R reference complete:", requested, "; backend:", backend, "\n")
