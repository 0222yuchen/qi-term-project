# qi-term-project
Trotter–Suzuki vs QSVT resource comparison on the 1D TFIM
$$H = -J\sum_{k=1}^{n-1} Z_k Z_{k+1} - h\sum_{k=1}^{n} X_k$$
## 環境
Python 3.13；`pip install numpy scipy pyqsp qiskit`（Qiskit 2.6.2、pyqsp 0.2.0）

## 檔案命名
所有 `.py` 放在根目錄，用前綴區分：

| 前綴 | 內容 |
|---|---|
| `trotter_*.py` | Trotter |
| `qsvt_*.py` | QSVT 電路 |
| `analysis_*.py` | 分析與作圖 |
| 無前綴 | 共用工具 |

數據放 `data/`，圖放 `figures/`。

## 共用工具
- `bessel_degree.py`：Jacobi–Anger 截斷，求多項式次數 d
- `qsp_check.py`：用 pyqsp 求 QSP 相位
- `phases.py`：相位換算成 QSVT 電路用的約定（電路約定寫在檔頭）
