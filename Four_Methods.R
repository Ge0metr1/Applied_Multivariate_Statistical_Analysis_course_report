rm(list = ls())
set.seed(123)
data(iris)

print_round_df <- function(df, digits = 4) {
  out <- df
  num_cols <- sapply(out, is.numeric)
  out[, num_cols] <- round(out[, num_cols], digits)
  print(out)
  invisible(out)
}


## 路径
if (!dir.exists("fig")) dir.create("fig")
if (!dir.exists("out")) dir.create("out")

## 数据
X <- iris[, 1:4]
y <- iris$Species

## 中文类别名 + 配色
cls_cn <- c("setosa" = "山鸢尾",
            "versicolor" = "变色鸢尾",
            "virginica" = "维吉尼亚鸢尾")
col_map <- c("setosa" = "#1b9e77", "versicolor" = "#d95f02", "virginica" = "#7570b3")
pt_col <- col_map[as.character(y)]

## 工具：二维均值点
add_class_means <- function(x2d, y_factor, pch = 4, cex = 1.8, lwd = 2) {
  df <- data.frame(x1 = x2d[, 1], x2 = x2d[, 2], cls = y_factor)
  means <- aggregate(df[, c("x1", "x2")], by = list(cls = df$cls), FUN = mean)
  points(means$x1, means$x2, pch = pch, cex = cex, lwd = lwd, col = "black")
  means
}

## 1) K-means：中心 + 划分结果 + 列联表 + 图
X_scaled <- scale(X)
x_mean <- attr(X_scaled, "scaled:center")
x_sd   <- attr(X_scaled, "scaled:scale")

run_kmeans <- function(K) {
  km <- kmeans(X_scaled, centers = K, nstart = 50)
  
  ## 聚类中心
  center_scaled <- km$centers
  center_raw <- sweep(center_scaled, 2, x_sd, "*")
  center_raw <- sweep(center_raw, 2, x_mean, "+")
  center_raw_df <- data.frame(Cluster = paste0("Cluster ", 1:K), center_raw)
  colnames(center_raw_df)[2:5] <- colnames(X)
  
  ## 类别划分结果
  assign_df <- data.frame(id = 1:nrow(X), Species = y, Cluster = km$cluster)
  
  ## 与真实类别的列联表
  tab <- table(True = y, Cluster = km$cluster)
  
  ## 保存
  write.csv(center_raw_df, sprintf("out/kmeans_centers_k%d.csv", K), row.names = FALSE, fileEncoding = "UTF-8")
  write.csv(assign_df, sprintf("out/kmeans_assign_k%d.csv", K), row.names = FALSE, fileEncoding = "UTF-8")
  write.csv(as.data.frame.matrix(tab), sprintf("out/kmeans_crosstab_k%d.csv", K), fileEncoding = "UTF-8")
  
  ## 控制台打印
  cat("\n===== K-means (K =", K, ") 聚类中心（原始量纲）=====\n")
  tmp <- center_raw_df
  tmp[, sapply(tmp, is.numeric)] <- round(tmp[, sapply(tmp, is.numeric)], 4)
  print(tmp)
  cat("\n===== K-means (K =", K, ") 类别划分列联表（真实类别 vs 聚类簇）=====\n")
  print(tab)
  
  ## 画图
  png(sprintf("fig/fig_kmeans_k%d.png", K), width = 1200, height = 900, res = 150)
  plot(X$Petal.Length, X$Petal.Width,
       col = km$cluster, pch = 16,
       xlab = "花瓣长度（Petal.Length）",
       ylab = "花瓣宽度（Petal.Width）",
       main = sprintf("K-均值聚类结果（K=%d）", K))
  points(center_raw[, 3], center_raw[, 4], pch = 8, cex = 1.7, lwd = 2, col = "black")
  legend("topleft", legend = paste0("簇 ", 1:K), col = 1:K, pch = 16, bty = "n")
  legend("bottomright", legend = "聚类中心", pch = 8, col = "black", bty = "n", lwd = 2)
  dev.off()
  
  invisible(km)
}

run_kmeans(2)
run_kmeans(3)
run_kmeans(4)


## 2) PCA：输出两个主成分（载荷）+ 解释率 + 图
pca_fit <- prcomp(X, center = TRUE, scale. = TRUE)

## 前两主成分载荷
loadings_2 <- pca_fit$rotation[, 1:2]
colnames(loadings_2) <- c("PC1", "PC2")
loadings_df <- data.frame(Variable = rownames(loadings_2), loadings_2, row.names = NULL)

## 方差解释率
pve <- (pca_fit$sdev^2) / sum(pca_fit$sdev^2)
pve_df <- data.frame(PC = paste0("PC", 1:length(pve)),
                     PVE = pve,
                     CumPVE = cumsum(pve))

write.csv(loadings_df, "out/pca_loadings_pc1_pc2.csv", row.names = FALSE, fileEncoding = "UTF-8")
write.csv(pve_df, "out/pca_variance_explained.csv", row.names = FALSE, fileEncoding = "UTF-8")

cat("\n===== PCA 前两主成分载荷（标准化变量）=====\n")
print_round_df(loadings_df, 4)
cat("\n===== PCA 方差解释率（PVE / 累计）=====\n")
print_round_df(pve_df, 4)

## PCA 图
Z_pca <- pca_fit$x[, 1:2]
png("fig/fig_pca.png", width = 1200, height = 900, res = 150)
plot(Z_pca[, 1], Z_pca[, 2],
     col = pt_col, pch = 16,
     xlab = "第一主成分（PC1）",
     ylab = "第二主成分（PC2）",
     main = "PCA 二维降维结果（PC1-PC2）")
add_class_means(Z_pca, y)
legend("topleft", legend = cls_cn[names(col_map)], col = col_map, pch = 16, bty = "n")
legend("bottomright", legend = "各类别投影均值点", pch = 4, col = "black", bty = "n", lwd = 2)
dev.off()


## 3) LDA：输出投影矩阵 W（LD1/LD2 系数）+ 图
if (!requireNamespace("MASS", quietly = TRUE)) {
  stop("需要 MASS 包：install.packages('MASS')")
}
lda_fit <- MASS::lda(Species ~ ., data = iris)

## MASS::lda 的 scaling：每列是判别轴的系数（相当于 W）
W <- lda_fit$scaling[, 1:2, drop = FALSE]
colnames(W) <- c("LD1", "LD2")
W_df <- data.frame(Variable = rownames(W), W, row.names = NULL)

write.csv(W_df, "out/lda_projection_matrix_W.csv", row.names = FALSE, fileEncoding = "UTF-8")

cat("\n===== LDA 投影矩阵 W（列为 LD1/LD2 系数）=====\n")
print_round_df(W_df, 4)

## LDA 图
Z_lda <- predict(lda_fit)$x[, 1:2]
png("fig/fig_lda.png", width = 1200, height = 900, res = 150)
plot(Z_lda[, 1], Z_lda[, 2],
     col = pt_col, pch = 16,
     xlab = "第一判别轴（LD1）",
     ylab = "第二判别轴（LD2）",
     main = "LDA 二维判别降维结果（LD1-LD2）")
add_class_means(Z_lda, y)
legend("topleft", legend = cls_cn[names(col_map)], col = col_map, pch = 16, bty = "n")
legend("bottomright", legend = "各类别投影均值点", pch = 4, col = "black", bty = "n", lwd = 2)
dev.off()


## 4) CCA：输出典型系数 a,b + 典型变量 U1,V1（每个样本）+ 图
X_view <- scale(iris[, 1:2])  # 花萼视图
Y_view <- scale(iris[, 3:4])  # 花瓣视图

cca_fit <- cancor(X_view, Y_view)

## 第一对典型系数
a1 <- cca_fit$xcoef[, 1]
b1 <- cca_fit$ycoef[, 1]

cca_coef_df <- data.frame(
  Variable = c(colnames(X_view), colnames(Y_view)),
  Coef_U1_a1 = c(a1, rep(NA, length(b1))),
  Coef_V1_b1 = c(rep(NA, length(a1)), b1)
)

write.csv(cca_coef_df, "out/cca_coefficients_first_pair.csv", row.names = FALSE, fileEncoding = "UTF-8")

cat("\n===== CCA 第一对典型系数（标准化视图变量）=====\n")
print_round_df(cca_coef_df, 4)
cat("\n===== CCA 典型相关系数（两对）=====\n")
print(round(cca_fit$cor, 4))

## 典型变量（每个样本）
U1 <- as.numeric(X_view %*% a1)
V1 <- as.numeric(Y_view %*% b1)

cca_scores_df <- data.frame(
  id = 1:nrow(iris),
  Species = y,
  U1 = U1,
  V1 = V1
)

write.csv(cca_scores_df, "out/cca_scores_U1_V1.csv", row.names = FALSE, fileEncoding = "UTF-8")

cat("\n===== CCA 第一对典型变量（前 10 行示例）=====\n")
print(head(cca_scores_df, 10))

## CCA 图
png("fig/fig_cca_u1v1.png", width = 1200, height = 900, res = 150)
plot(U1, V1,
     col = pt_col, pch = 16,
     xlab = "第一典型变量（U1，花萼视图）",
     ylab = "第一典型变量（V1，花瓣视图）",
     main = "CCA 第一对典型变量关系图（U1-V1）")
means_cca <- aggregate(cca_scores_df[, c("U1", "V1")],
                       by = list(cls = cca_scores_df$Species), FUN = mean)
points(means_cca$U1, means_cca$V1, pch = 4, cex = 1.9, lwd = 2, col = "black")
legend("topleft", legend = cls_cn[names(col_map)], col = col_map, pch = 16, bty = "n")
legend("bottomright", legend = "各类别投影均值点", pch = 4, col = "black", bty = "n", lwd = 2)
dev.off()

cat("\n========== 文件输出完成 ==========\n")
cat("图片：", file.path(getwd(), "fig"), "\n")
cat("数值结果：", file.path(getwd(), "out"), "\n")