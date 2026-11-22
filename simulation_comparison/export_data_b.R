# Export the original Scenario III R data once; preserve existing datasets.
args <- commandArgs(trailingOnly=TRUE)
repetitions <- if (length(args)) as.integer(args[1]) else 1000L
output_dir <- if (length(args) >= 2) args[2] else "simulation_comparison/results/tmle_b"
if (is.na(repetitions) || repetitions < 2 || repetitions > 1000) stop("Use 2 to 1000 replications.")
dir.create(file.path(output_dir, "data"), recursive=TRUE, showWarnings=FALSE)
source("MNAR3_monotone_simulation_tudy/datagen.R")
set.seed(112789)
seeds <- floor(runif(1000) * 10^8)
saved <- 0L
for (m in seq_len(repetitions)) {
  path <- file.path(output_dir, sprintf("data/rep_%04d.csv.gz", m))
  if (file.exists(path)) {
    existing <- tryCatch(read.csv(gzfile(path)), error=function(e) NULL)
    if (!is.null(existing) && nrow(existing) == 2500L && ncol(existing) == 10L) next
    if (!file.rename(path, paste0(path, ".incomplete"))) stop("Cannot preserve incomplete dataset: ", path)
  }
  set.seed(seeds[m])
  df <- datagen(2500)
  temporary <- paste0(path, ".tmp")
  con <- gzfile(temporary, "wt")
  write.csv(df, con, row.names=FALSE, na="NA")
  close(con)
  if (!file.rename(temporary, path)) stop("Cannot finalize dataset: ", path)
  saved <- saved + 1L
  if (m %% 100 == 0) {
    cat("R datasets available:", m, "\n")
    flush.console()
  }
}
write.csv(data.frame(replication=seq_len(repetitions), seed=seeds[seq_len(repetitions)]),
          file.path(output_dir, "replication_seeds.csv"), row.names=FALSE)
cat("Created", saved, "missing R datasets; preserved", repetitions - saved, "existing files.\n")
