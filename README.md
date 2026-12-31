# qi-term-project
Trotter–Suzuki vs QSVT resource comparison on the 1D TFIM

## 問題
一維橫場 Ising 模型（TFIM），開放邊界，$n$ 個自旋：

$$H = -J\sum_{k=1}^{n-1} Z_k Z_{k+1} - h\sum_{k=1}^{n} X_k$$

目標是用Trotter-Suzuki/QSVT建構近似電路，並比較兩種方法達到相同精度所需的量子資源（CNOT 數、深度、qubit 數、後選擇成功機率）。

## 環境與模擬條件
- Python 3.13；`pip install numpy scipy pyqsp qiskit`（Qiskit 2.6.2、pyqsp 0.2.0）
- 參數：$J = h = 1$；$t = 1, 2, 4$；$\varepsilon = 0.1, 0.01, 0.001$
- 系統大小：Trotter $n = 2, 4, 6, 8$；QSVT $n = 2, 4, 6$
- 誤差：與精確演化 $e^{-iHt}$（SciPy `expm`）的算符 2-norm 距離

## 檔案命名
所有 `.py` 放在根目錄，用前綴區分：

| 前綴 | 內容 |
|---|---|
| `trotter_*.py` | Trotter |
| `qsvt_*.py` | QSVT 電路 |
| `analysis_*.py` | 分析與作圖 |
| 無前綴 | 共用工具 |

數據放 `data/`，圖放 `figures/`。

## 程式檔案

### 共用工具（QSVT 的古典部分）
- `bessel_degree.py`：在目標精度下求 Jacobi–Anger 展開的截斷次數 d。
- `qsp_check.py`：用 pyqsp 求 $\tfrac12\cos(\tau x)$ 與 $\tfrac12\sin(\tau x)$ 的 QSP 相位（$W(x)$ convention）。
- `phases.py`：把 pyqsp 的相位從 $W(x)$ convention 換成電路用的 reflection（$R(x)$）convention，並調整頭尾相位以取出目標多項式。

### Trotter
- `trotter_JupyterNotebook.ipynb`：建構一階與二階 Trotter 電路，計算與精確演化的誤差，對 $n = 2, 4, 6, 8$、$t = 1, 2, 4$、三個 $\varepsilon$ 搜尋最小 $r$，並統計 transpile 後的 CNOT 數、深度與閘數。

### QSVT
- `qsvt_ising.py`：QSVT 電路的完整流程示範：建構 Hamiltonian、LCU block encoding（PREP/SELECT）與帶 phase qubit 的 QSVT 電路，驗證 block encoding 與反射性質，並把 $\langle Z_0\rangle$ 隨時間的演化與精確解比較。
- `qsvt_ising_trotter_aligned.py`：在與 Trotter 相同的參數（$n$、$t$、$\varepsilon$）下，搜尋 QSVT 的最小 $d$，transpile 後輸出 CNOT 數、深度、qubit 數與後選擇機率（CSV 輸出到 stdout）。

### 分析
- `analysis_diag.py`：檢查參考解。對 $n = 2, 4, 6$、$t = 1, 2, 4$，比較對角化得到的 $e^{-iHt}$ 與 `expm` 的結果，確認兩者差距小於 $10^{-11}$。

## 數據（`data/`）
- `degree_scan.csv`：QSVT 每個 $(n, t, d)$ 的誤差、CNOT、深度、後選擇機率等（約 520 筆；CNOT 欄位用 Qiskit 2.5.2 計數）。
- `fixed_precision.csv`：固定精度下，各方法的最小 $r$ 或 $d$ 與對應資源。
- `fixed_cnot_sweep.csv`：各方法每個 $r$ 或 $d$ 的誤差與 CNOT 數，用於固定 CNOT 預算的比較。
- `qsvt_benchmark_A_*_N=*.csv`：QSVT benchmark（$n = 2, 4, 6, 8$），含 $d$、各項誤差、CNOT、深度與成功機率。

## 圖（`figures/`）
- `fixed_precision_cnot.png`、`fixed_precision_depth.png`、`fixed_precision_qubits.png`：固定精度下的 CNOT 數、深度、qubit 數比較。
- `fixed_cnot_accuracy.png`：固定 CNOT 預算下可達到的最小誤差。
- `qsvt_dynamics_*_N4_dynamics.png`、`qsvt_dynamics_*_N4_errors.png`：$n = 4$ 時 QSVT 的 $\langle Z_0\rangle$ 演化與誤差。
