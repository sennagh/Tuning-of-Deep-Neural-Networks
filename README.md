# Tuning-of-Deep-Neural-Networks
#Page 238
target <- "age"
task.type <- "classif"
nobs <- 1e4
nfactors <- "high"
nnumericals <- "high"
cardinality <- "high"
data.seed <- 1
cachedir <- "oml.cache"
prop <- 2 / 3
dfCensus <- getDataCensus(
task.type = task.type,
nobs = nobs,
nfactors = nfactors,
nnumericals = nnumericals,
cardinality = cardinality,
data.seed = data.seed,
cachedir = cachedir,
target = target
)

#Page 239
data <- getGenericTrainValTestData(dfGeneric = dfCensus, prop = prop)
batch_size <- 32
specList <- genericDataPrep(data = data, batch_size = batch_size)
train_ds_generic <-
df_to_dataset(data$trainGeneric, batch_size = batch_size)
val_ds_generic <-
df_to_dataset(data$valGeneric, shuffle = FALSE, batch_size = batch_size)
train_ds %>%
reticulate::as_iterator() %>%
reticulate::iter_next()

#Page 240
specGeneric <- feature_spec(dataset = train_ds_generic, target ˜ .)

#Page 242 & 243
minLevelSizeEmbedding <- 100
embeddingDim <- floor(log(minLevelSizeEmbedding))
df <- data$trainGeneric
df <- df[-which(names(df) == "target")]
embeddingVars <-
names(df %>%
mutate_if(is.character, factor) %>%
select_if(˜ is.factor(.) & nlevels(.) > minLevelSizeEmbedding))
noEmbeddingVars <-
names(df %>%
mutate_if(is.character, factor) %>%
select_if(˜ is.factor(.) & nlevels(.) <= minLevelSizeEmbedding))
specGeneric <- specGeneric %>%
step_numeric_column(all_numeric(),
normalizer_fn = scaler_standard()
) %>%
step_categorical_column_with_vocabulary_list(all_nominal()) %>%
step_indicator_column(matches(noEmbeddingVars)) %>%
step_embedding_column(matches(embeddingVars), dimension = embeddingDim)
specGeneric_prep <- fit(specGeneric)
specList <- genericDataPrep(data = data, batch_size = batch_size)

#Page 246
kerasConf <- getKerasConf()
kerasConf$clearSession <- TRUE
kerasConf$verbose <- 0
cfg <- getModelConf(model = "dl")

#Page 248 & 249
layer <-
layer_dense_features(
feature_columns = dense_features(specList$specGeneric_prep)
)
specList$train_ds_generic %>%
reticulate::as_iterator() %>%
reticulate::iter_next() %>%
layer()
with(tf$device("/cpu:0"), {
historyD <-
model %>%
fit(dataset_use_spec(specList$train_ds_generic,
spec = specList$specGeneric_prep
),
epochs = 25,
validation_data =
dataset_use_spec(
specList$val_ds_generic,
specList$specGeneric_prep
),
verbose = 0
)
})

#Page 251
model %>%
evaluate(specList$test_ds_generic %>%
dataset_use_spec(specList$specGeneric_prep), verbose = 0)

#Page 252
startCensusRun(model = "dl")
