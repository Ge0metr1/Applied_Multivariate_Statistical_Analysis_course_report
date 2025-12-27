## 载入数据
data(iris)

X <- as.matrix(iris[, 1:4])   # 150 x 4
y <- iris$Species
p <- ncol(X)
n <- nrow(X)
classes <- levels(y)
C <- length(classes)

## 数据集基本信息
cat("===== Iris 数据集基本信息 =====\n")
cat("类别数 C =", C, "\n")
cat("样本总数 n =", n, "\n")
cat("特征数 p =", p, "\n")
cat("各类别样本数：\n")
print(table(y))
cat("\n")

## 基本统计描述
cat("===== 总体描述统计（均值/标准差/最小/最大） =====\n")
overall_stats <- data.frame(
  mean = colMeans(X),
  sd   = apply(X, 2, sd),
  min  = apply(X, 2, min),
  max  = apply(X, 2, max)
)
print(round(overall_stats, 4))
cat("\n")

#cat("===== 分类别描述统计（均值/标准差） =====\n")
#by_class_mean <- aggregate(iris[, 1:4], by = list(Species = y), FUN = mean)
#by_class_sd   <- aggregate(iris[, 1:4], by = list(Species = y), FUN = sd)
#cat("各类均值：\n"); print(round(by_class_mean, 4))
#cat("各类标准差：\n"); print(round(by_class_sd, 4))
#cat("\n")

## 关键统计量计算：m_k, S_k, m
cat("===== 关键统计量：各类均值向量 m_k 与协方差矩阵 S_k =====\n")
m_list <- list()
S_list <- list()
n_list <- integer(C)

for (k in seq_along(classes)) {
  cls <- classes[k]
  idx <- which(y == cls)
  Xk <- X[idx, , drop = FALSE]
  n_k <- nrow(Xk)
  n_list[k] <- n_k
  
  m_k <- colMeans(Xk)
  S_k <- cov(Xk)  # 样本协方差 (1/(n_k-1))
  
  m_list[[cls]] <- m_k
  S_list[[cls]] <- S_k
  
  cat("---- 类别:", cls, " (n_k =", n_k, ") ----\n")
  cat("m_k =\n"); print(round(m_k, 4))
  cat("S_k =\n"); print(round(S_k, 4))
  cat("\n")
}

m <- colMeans(X)
cat("===== 整体均值向量 m =====\n")
print(round(m, 4))
cat("\n")

## 计算散度矩阵：S_W, S_B, S_T，并验证 S_T = S_W + S_B
## S_W = sum_k sum_i (x_ki - m_k)(x_ki - m_k)^T
S_W <- matrix(0, p, p)
for (k in seq_along(classes)) {
  cls <- classes[k]
  idx <- which(y == cls)
  Xk <- X[idx, , drop = FALSE]
  mk <- m_list[[cls]]
  Xk_centered <- sweep(Xk, 2, mk, "-")
  S_W <- S_W + t(Xk_centered) %*% Xk_centered
}

## S_B = sum_k n_k (m_k - m)(m_k - m)^T
S_B <- matrix(0, p, p)
for (k in seq_along(classes)) {
  cls <- classes[k]
  mk <- m_list[[cls]]
  nk <- n_list[k]
  diff <- matrix(mk - m, ncol = 1)
  S_B <- S_B + nk * (diff %*% t(diff))
}

## S_T = sum_i (x_i - m)(x_i - m)^T
X_centered <- sweep(X, 2, m, "-")
S_T <- t(X_centered) %*% X_centered

cat("===== 类内散度矩阵 S_W =====\n")
print(round(S_W, 4))
cat("\n")

cat("===== 类间散度矩阵 S_B =====\n")
print(round(S_B, 4))
cat("\n")

cat("===== 总体散度矩阵 S_T =====\n")
print(round(S_T, 4))
cat("\n")

## 验证 S_T = S_W + S_B
diff_mat <- S_T - (S_W + S_B)
fro_norm <- sqrt(sum(diff_mat^2))
cat("===== 验证 S_T = S_W + S_B =====\n")
cat("|| S_T - (S_W + S_B) ||_F =", format(fro_norm, scientific = TRUE), "\n")
cat("（数值误差接近 0 则验证通过）\n\n")

## 标准化数据
X_scaled <- scale(X)
cat("===== 标准化后数据检查：每列均值与标准差 =====\n")
print(round(colMeans(X_scaled), 6))
print(round(apply(X_scaled, 2, sd), 6))

