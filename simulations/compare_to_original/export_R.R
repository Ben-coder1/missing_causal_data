# Export the authors' simulated datasets and (optionally) their per-dataset estimates.
#
# Usage (from simulations/compare_to_original/):
#   Rscript export_R.R data      [reps]   # base R only: datasets, via their datagen.R
#   Rscript export_R.R estimates [reps]   # their estimator scripts (needs glm2, mice, ...)
#
# Their code in original_R/ is used unchanged. Each of their scripts defines
# myfunc(m), which sets set.seed(112789), draws seeds <- floor(runif(1000)*10^8),
# calls set.seed(seeds[m]) and then datagen(2500). We reproduce exactly that for
# the data export, and for the estimates we evaluate their myfunc definition as
# written and call it for m = 1..reps (with parallel::mclapply instead of their
# doParallel/foreach cluster; the function and its seeds are identical).

args <- commandArgs(trailingOnly = TRUE)
mode <- if (length(args) >= 1) args[1] else "data"
reps <- if (length(args) >= 2) as.integer(args[2]) else 1000L
cores <- as.integer(Sys.getenv("R_CORES", "10"))
here <- getwd()

# Paper scenario -> released study folder (see README.md for how this was checked).
STUDIES <- c(I = "MAR_simulation_study",
             II = "MNAR2_simulation_study",
             III = "MNAR3_monotone_simulation_tudy")

# Estimator scripts per scenario: (method, spec, relative path).
SCRIPTS <- list(
  I = rbind(c("TMLE", "correct", "tmle.R"),
            c("TMLE", "misspecified_outcome", "Misspecify/tmle_mis_out.R"),
            c("TMLE", "misspecified_exposure", "Misspecify/tmle_mis_ipw.R"),
            c("IPW", "correct", "IPW.R"), c("IPW", "misspecified_exposure", "Misspecify/IPW.R"),
            c("ICE", "correct", "ICE.R"), c("ICE", "misspecified_outcome", "Misspecify/ICE.R"),
            c("CC", "correct", "cc_tmle/cc.R"), c("CC", "misspecified_outcome", "cc_tmle/cc_mis_out.R"),
            c("CC", "misspecified_exposure", "cc_tmle/cc_mis_ipw.R")),
  II = rbind(c("TMLE", "correct", "tmle.R"),
             c("TMLE", "misspecified_outcome", "misspecify/tmle_mis_out.R"),
             c("TMLE", "misspecified_exposure", "misspecify/tmle_mis_ipw.R"),
             c("IPW", "correct", "IPW.R"), c("IPW", "misspecified_exposure", "misspecify/IPW.R"),
             c("ICE", "correct", "ICE.R"), c("ICE", "misspecified_outcome", "misspecify/ICE.R"),
             c("CC", "correct", "cc_tmle/cc.R"), c("CC", "misspecified_outcome", "cc_tmle/cc_mis_out.R"),
             c("CC", "misspecified_exposure", "cc_tmle/cc_mis_ipw.R")),
  III = rbind(c("TMLE", "correct", "tmle.R"),
              c("TMLE", "misspecified_outcome", "misspecify/tmle_mis_out.R"),
              c("TMLE", "misspecified_exposure", "misspecify/tmle_mis_ipw.R"),
              c("IPW", "correct", "IPW.R"), c("IPW", "misspecified_exposure", "misspecify/IPW.R"),
              c("ICE", "correct", "ICE.R"), c("ICE", "misspecified_outcome", "misspecify/ICE.R"),
              c("CC", "correct", "cc_tmle/cc.R"), c("CC", "misspecified_outcome", "cc_tmle/cc_mis_out.R"),
              c("CC", "misspecified_exposure", "cc_tmle/cc_mis_ipw.R"))
)

their_dataset <- function(datagen, m) {
  # Verbatim from their myfunc: the seed sequence, then datagen(N).
  set.seed(112789)
  seeds = floor(runif(1000)*10^8);
  set.seed(seeds[m])
  N <- 2500
  datagen(N)
}

if (mode == "data") {
  for (s in names(STUDIES)) {
    env <- new.env()
    sys.source(file.path(here, "original_R", STUDIES[[s]], "datagen.R"), envir = env)
    frames <- lapply(seq_len(reps), function(m) {
      df <- their_dataset(env$datagen, m); df$rep <- m; df
    })
    out <- do.call(rbind, frames)
    path <- file.path(here, "data", sprintf("scenario_%s.csv", s))
    write.csv(out, path, row.names = FALSE, na = "")
    cat(sprintf("Scenario %s (%s): %d datasets -> %s\n", s, STUDIES[[s]], reps, path))
  }
} else if (mode == "estimates") {
  rows <- list()
  for (s in names(STUDIES)) {
    tab <- SCRIPTS[[s]]
    for (i in seq_len(nrow(tab))) {
      script <- file.path(here, "original_R", STUDIES[[s]], tab[i, 3])
      exprs <- parse(script)
      env <- new.env()
      # Evaluate only their `myfunc = function(m) {...}` definition, unchanged.
      for (e in exprs) {
        if (is.call(e) && as.character(e[[1]]) %in% c("=", "<-") &&
            identical(as.character(e[[2]]), "myfunc")) eval(e, env)
      }
      old <- setwd(dirname(script))  # their myfunc sources "datagen.R" from here
      t0 <- Sys.time()
      est <- unlist(parallel::mclapply(seq_len(reps), env$myfunc, mc.cores = cores))
      setwd(old)
      cat(sprintf("Scenario %s %-5s %-22s %s: %.1fs\n", s, tab[i, 1], tab[i, 2], tab[i, 3],
                  as.numeric(difftime(Sys.time(), t0, units = "secs"))))
      rows[[length(rows) + 1]] <- data.frame(scenario = s, method = tab[i, 1], spec = tab[i, 2],
                                             script = tab[i, 3], rep = seq_len(reps), estimate = est)
    }
  }
  write.csv(do.call(rbind, rows), file.path(here, "results", "R_estimates.csv"), row.names = FALSE)
} else stop("mode must be 'data' or 'estimates'")
