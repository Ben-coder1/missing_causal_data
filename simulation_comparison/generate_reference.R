# Run from the repository root. Uses the original generator and estimator
# function bodies, without starting their simulation clusters or loading
# unrelated packages. The original glm2 fitting backend is required.
args <- commandArgs(trailingOnly=TRUE)
repetitions <- if (length(args)) as.integer(args[1]) else 1000L
if (is.na(repetitions) || repetitions < 2 || repetitions > 1000) {
  stop("Use between 2 and 1000 replications (original seed list has length 1000).")
}
output_dir <- if (length(args) >= 2) args[2] else "simulation_comparison/results"
dir.create(file.path(output_dir, "data"), recursive=TRUE, showWarnings=FALSE)
.libPaths(c("simulation_comparison/r_library", .libPaths()))
if (!requireNamespace("glm2", quietly=TRUE)) stop("Install glm2 before running the reference.")
glm2 <- glm2::glm2
backend <- paste("glm2", packageVersion("glm2"))
writeLines(c(paste("R:", R.version.string), paste("Outcome backend:", backend),
             "Original scripts, sample size 2500, set.seed(112789), original seed list."),
           file.path(output_dir, "r_backend.txt"))

scripts <- c(
  correct="MNAR2_simulation_study/tmle.R",
  misspecified_outcome="MNAR2_simulation_study/misspecify/tmle_mis_out.R",
  misspecified_probabilities="MNAR2_simulation_study/misspecify/tmle_mis_ipw.R"
)
all_results <- list()
for (scenario in names(scripts)) {
  lines <- readLines(scripts[[scenario]], warn=FALSE)
  first <- grep("^myfunc = function", lines)
  last <- grep("^test = foreach", lines) - 1L
  body <- lines[first:last]
  body <- body[!grepl("library\\(|setDTthreads", body)]
  body <- gsub('source("datagen.R")',
               'source("MNAR2_simulation_study/datagen.R")', body, fixed=TRUE)
  if (scenario == "correct") {
    # Save the exact datasets seen by both implementations. write.csv does
    # not consume RNG state, and all scenario generators/seeds are identical.
    body <- gsub("df <- datagen(N)", paste0(
      "df <- datagen(N)\n",
      "  con <- gzfile(file.path(output_dir, sprintf('data/rep_%04d.csv.gz', m)), 'wt')\n",
      "  write.csv(df, con, row.names=FALSE, na='NA')\n  close(con)"), body, fixed=TRUE)
  }
  eval(parse(text=body))
  for (m in seq_len(repetitions)) {
    estimate <- myfunc(m)
    all_results[[length(all_results) + 1L]] <- data.frame(
      scenario=scenario, replication=m, r_estimate=estimate)
    if (m %% 100 == 0) cat(scenario, m, "completed\n")
  }
  write.csv(do.call(rbind, all_results), file.path(output_dir, "r_estimates.csv"),
            row.names=FALSE)
}
cat("R reference complete; backend:", backend, "\n")
