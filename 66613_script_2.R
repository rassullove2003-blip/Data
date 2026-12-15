# Packages
library(rpart)

# 1. Read data
train <- read.csv("student_train_interview_score.csv")
test <- read.csv("student_test_interview_score.csv")

# Check data
dim(train)
dim(test)

head(train)
head(test)

str(train)
str(test)

# 2. Convert variables to numeric
# Some variables may be stored as character. They contain numeric values, so convert them.

for (i in 1:ncol(train)) {
  if (is.character(train[, i])) {
    train[, i] <- as.numeric(as.character(train[, i]))
  }
}

for (i in 1:ncol(test)) {
  if (is.character(test[, i])) {
    test[, i] <- as.numeric(as.character(test[, i]))
  }
}

str(train)
str(test)

# 3. Check missing values
colSums(is.na(train))
colSums(is.na(test))

# 4. Basic summary statistics
summary(train)
summary(test)

# 5. Check duplicated observations
sum(duplicated(train))
sum(duplicated(test))

# 6. Target variable distribution
hist(
  train$interview_score,
  main = "Distribution of Interview Score",
  xlab = "Interview Score",
  breaks = 30
)

boxplot(
  train$interview_score,
  main = "Boxplot of Interview Score",
  ylab = "Interview Score"
)

# 7. Histograms of predictors
par(mfrow = c(3, 3))

hist(train$cgpa,
     main = "CGPA",
     xlab = "CGPA")

hist(train$projects,
     main = "Projects",
     xlab = "Projects")

hist(train$communication_skills,
     main = "Communication Skills",
     xlab = "Score")

hist(train$internship,
     main = "Internship",
     xlab = "Internship")

hist(train$programming_skills,
     main = "Programming Skills",
     xlab = "Score")

hist(train$technical_skills,
     main = "Technical Skills",
     xlab = "Score")

hist(train$certifications,
     main = "Certifications",
     xlab = "Certifications")

hist(train$aptitude,
     main = "Aptitude",
     xlab = "Aptitude")

hist(train$academic_percentage,
     main = "Academic Percentage",
     xlab = "Percentage")

par(mfrow = c(1, 1))

# 8. Correlation analysis
cor_matrix <- cor(train, use = "complete.obs")

print(cor_matrix)

# Correlation with target
target_cor <- cor_matrix[, "interview_score"]

print(sort(target_cor, decreasing = TRUE))

# Plot correlation with target
target_cor_without_target <- target_cor[
  names(target_cor) != "interview_score"
]

barplot(
  sort(target_cor_without_target),
  main = "Correlation with Interview Score",
  horiz = TRUE,
  las = 1
)

# 9. Train / validation split
set.seed(123)

n <- nrow(train)

validation_size <- round(0.20 * n)

validation_index <- sample(
  1:n,
  size = validation_size
)

validation_data <- train[validation_index, ]

training_data <- train[-validation_index, ]

dim(training_data)
dim(validation_data)

# 10. Treat missing values
# Median values are calculated only from the training data to avoid data leakage.
for (col in names(training_data)) {
  
  if (col != "interview_score") {
    
    med <- median(
      training_data[, col],
      na.rm = TRUE
    )
    
    training_data[is.na(training_data[, col]), col] <- med
    
    validation_data[is.na(validation_data[, col]), col] <- med
    
    test[is.na(test[, col]), col] <- med
  }
}

# Check again
colSums(is.na(training_data))
colSums(is.na(validation_data))
colSums(is.na(test))

# 11. Multicollinearity checking
# VIF calculation function
calculate_vif <- function(data) {
  
  predictors <- names(data)
  
  vif_values <- numeric(length(predictors))
  
  for (i in 1:length(predictors)) {
    
    other_vars <- predictors[-i]
    
    formula <- as.formula(
      paste(
        predictors[i],
        "~",
        paste(other_vars, collapse = " + ")
      )
    )
    
    model <- lm(
      formula,
      data = data
    )
    
    r2 <- summary(model)$r.squared
    
    vif_values[i] <- 1 / (1 - r2)
  }
  
  result <- data.frame(
    Variable = predictors,
    VIF = vif_values
  )
  
  return(result)
}

predictor_data <- training_data[
  ,
  setdiff(
    names(training_data),
    "interview_score"
  )
]

vif_result <- calculate_vif(predictor_data)

print(vif_result)

# 12. Check outliers
par(mfrow = c(3, 3))

boxplot(
  training_data$cgpa,
  main = "CGPA"
)

boxplot(
  training_data$projects,
  main = "Projects"
)

boxplot(
  training_data$communication_skills,
  main = "Communication Skills"
)

boxplot(
  training_data$internship,
  main = "Internship"
)

boxplot(
  training_data$programming_skills,
  main = "Programming Skills"
)

boxplot(
  training_data$technical_skills,
  main = "Technical Skills"
)

boxplot(
  training_data$certifications,
  main = "Certifications"
)

boxplot(
  training_data$aptitude,
  main = "Aptitude"
)

boxplot(
  training_data$academic_percentage,
  main = "Academic Percentage"
)

par(mfrow = c(1, 1))

# 13. Treat extreme outliers
# IQR capping is applied using limits calculated only from the training data.
cap_outliers <- function(x, lower, upper) {
  
  x[x < lower] <- lower
  x[x > upper] <- upper
  
  return(x)
}

outlier_variables <- c(
  "cgpa",
  "communication_skills",
  "programming_skills",
  "technical_skills",
  "aptitude",
  "academic_percentage"
)

# Store the limits calculated from training data
outlier_limits <- list()

for (col in outlier_variables) {
  
  q1 <- quantile(
    training_data[, col],
    0.25,
    na.rm = TRUE
  )
  
  q3 <- quantile(
    training_data[, col],
    0.75,
    na.rm = TRUE
  )
  
  iqr_value <- q3 - q1
  
  lower <- q1 - 1.5 * iqr_value
  upper <- q3 + 1.5 * iqr_value
  
  outlier_limits[[col]] <- c(
    lower = lower,
    upper = upper
  )
  
  training_data[, col] <- cap_outliers(
    training_data[, col],
    lower,
    upper
  )
  
  validation_data[, col] <- cap_outliers(
    validation_data[, col],
    lower,
    upper
  )
  
  test[, col] <- cap_outliers(
    test[, col],
    lower,
    upper
  )
}

# 14. RMSE function
rmse <- function(actual, predicted) {
  
  sqrt(
    mean(
      (actual - predicted)^2
    )
  )
}

# 15. Model 1 - Linear Regression
model_linear <- lm(
  interview_score ~ .,
  data = training_data
)

summary(model_linear)

pred_linear <- predict(
  model_linear,
  newdata = validation_data
)

rmse_linear <- rmse(
  validation_data$interview_score,
  pred_linear
)

print(
  paste(
    "Linear Regression RMSE:",
    rmse_linear
  )
)

# 16. Improved Linear Regression
# A squared CGPA term is added to test a possible nonlinear relationship.An interaction between communication and programming skills is also tested.

model_linear_improved <- lm(
  interview_score ~ .
  + I(cgpa^2)
  + communication_skills:programming_skills,
  data = training_data
)

summary(model_linear_improved)

pred_linear_improved <- predict(
  model_linear_improved,
  newdata = validation_data
)

rmse_linear_improved <- rmse(
  validation_data$interview_score,
  pred_linear_improved
)

print(
  paste(
    "Improved Linear Regression RMSE:",
    rmse_linear_improved
  )
)

# 17. Model 2 - Regression Tree
model_tree <- rpart(
  interview_score ~ .,
  data = training_data,
  method = "anova",
  control = rpart.control(
    maxdepth = 5,
    minsplit = 20,
    cp = 0.01
  )
)

print(model_tree)

# Tree plot
plot(model_tree)
text(
  model_tree,
  cex = 0.7
)

# Predictions
pred_tree <- predict(
  model_tree,
  newdata = validation_data
)

rmse_tree <- rmse(
  validation_data$interview_score,
  pred_tree
)

print(
  paste(
    "Regression Tree RMSE:",
    rmse_tree
  )
)

# 18. Model comparison
model_results <- data.frame(
  
  Model = c(
    "Linear Regression",
    "Improved Linear Regression",
    "Regression Tree"
  ),
  
  RMSE = c(
    rmse_linear,
    rmse_linear_improved,
    rmse_tree
  )
)

print(model_results)

# Plot model comparison
barplot(
  model_results$RMSE,
  names.arg = model_results$Model,
  main = "Model Comparison using RMSE",
  ylab = "RMSE",
  las = 2
)

# 19. Select best model
best_model_name <- model_results$Model[
  which.min(model_results$RMSE)
]

print(
  paste(
    "Best model:",
    best_model_name
  )
)

# 20. Prepare complete training data
# Before fitting the final model, apply the same preprocessing to the complete training data.

final_train <- train

for (col in names(final_train)) {
  
  if (col != "interview_score") {
    
    med <- median(
      training_data[, col],
      na.rm = TRUE
    )
    
    final_train[is.na(final_train[, col]), col] <- med
  }
}

# Apply the outlier limits calculated from the original training split.

for (col in outlier_variables) {
  
  lower <- outlier_limits[[col]]["lower"]
  upper <- outlier_limits[[col]]["upper"]
  
  final_train[, col] <- cap_outliers(
    final_train[, col],
    lower,
    upper
  )
}

# 21. Train final model using all training data
if (best_model_name == "Linear Regression") {
  
  final_model <- lm(
    interview_score ~ .,
    data = final_train
  )
  
}

if (best_model_name == "Improved Linear Regression") {
  
  final_model <- lm(
    interview_score ~ .
    + I(cgpa^2)
    + communication_skills:programming_skills,
    data = final_train
  )
  
}

if (best_model_name == "Regression Tree") {
  
  final_model <- rpart(
    interview_score ~ .,
    data = final_train,
    method = "anova",
    control = rpart.control(
      maxdepth = 5,
      minsplit = 20,
      cp = 0.01
    )
  )
}

# Check final model
print(final_model)

# 22. Predict test data
test_predictions <- predict(
  final_model,
  newdata = test
)

# 23. Check predictions
summary(test_predictions)

head(test_predictions)

length(test_predictions)

# 24. Create prediction file
prediction_file <- data.frame(
  Y = test_predictions
)

# Save CSV
write.csv(
  prediction_file,
  "66613_prediction.csv",
  row.names = FALSE
)