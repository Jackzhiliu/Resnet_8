

Convergence-Guaranteed Filter-Learning System for ResNet

Symbol List

Symbol	Meaning
k	Iteration index within a mini-batch
b	Mini-batch index
j	Index of filter learning system
i	Filter index in convolution layer
‖·‖	Euclidean norm
Tr	Matrix trace

Each filter learning system j contains two subsystems:

j1 : main convolution block
j2 : residual convolution block


⸻

1 Training Protocol

Mini-batch training is adopted.

Let

b = mini-batch index
k = sample index inside the mini-batch

Training rule:

Within mini-batch b

Conv filter updates use classifier weights W[b−1]
FC weight updates use convolution weights V[b−1]

All updates are per-sample.

After finishing the mini-batch:

W[b], V[b]

become the new weights for the next mini-batch.

Initialization:

V[0], W[0]

are randomly initialized.

⸻

2 Filter Learning System Structure

Each filter learning system j has two subblocks.

Subsystem j1

Pipeline:

X_f_j1(k)
→ Conv_j1(V̂_j1(k))
→ Adjustable ReLU R̂_a_j1
→ Flatten F
→ FC_j1(Ŵ_j1(k))
→ activation φ
→ ŷ1


⸻

Subsystem j2 (Residual path)

Pipeline:

X_f_j2(k)
→ Conv_j2(V̂_j2(k))
→ + S_j X_f_j1(k)    (skip connection)
→ Adjustable ReLU R̂_a_j2
→ Flatten F
→ FC_j2(Ŵ_j2(k))
→ activation φ
→ ŷ2

Here

S_j

is a fixed skip projection operator.

⸻

3 Convolution Subsystem j1

Estimated output:

\hat{y}_{f_{j1}}(k)
=
\phi
\left(
W^{[b-1]}_{j1}
F
\hat{R}_{a_{j1}}
\left(
X_{f_{j1}}(k)\hat{V}_{j1}(k)
\right)
\right)

(1)

⸻

Ideal output:

y(k)=
\phi
\left(
W^{[b-1]}_{j1}
F
R_{a_{j1}}
(
X_{f_{j1}}(k)V^{[b]}_{j1}
)
\right)
+
\varepsilon^{[b]}_{f_{j1}}(k)

(2)

⸻

Error:

e_{f_{j1}}(k)
=
y(k)-\hat{y}_{f_{j1}}(k)

(3)

⸻

4 Convolution Subsystem j2 (Residual)

Estimated output:

\hat{y}_{f_{j2}}(k)
=
\phi
\left(
W^{[b-1]}_{j2}
F
\hat{R}_{a_{j2}}
(
X_{f_{j2}}(k)\hat{V}_{j2}(k)
+
S_jX_{f_{j1}}(k)
)
\right)

(4)

⸻

Ideal output:

y(k)=
\phi
\left(
W^{[b-1]}_{j2}
F
R_{a_{j2}}
(
X_{f_{j2}}(k)V^{[b]}_{j2}
+
S_jX_{f_{j1}}(k)
)
\right)
+
\varepsilon^{[b]}_{f_{j2}}(k)

(5)

⸻

Error:

e_{f_{j2}}(k)=y(k)-\hat{y}_{f_{j2}}(k)

(6)

⸻

5 FC Subsystem j1

During FC update

conv weights fixed to V[b−1]

Feature vector:

\sigma^{[b-1]}_{j1}(k)
=
F R
(
X_{f_{j1}}(k)V^{[b-1]}_{j1}
)

⸻

Estimated output:

\hat{y}_{c_{j1}}(k)
=
\phi
(
\hat{W}_{j1}(k)\sigma^{[b-1]}_{j1}(k)
)

(7)

⸻

Ideal output:

y(k)=
\phi
(
W^{[b]}_{j1}\sigma^{[b-1]}_{j1}(k)
)
+
\varepsilon^{[b]}_{c_{j1}}(k)

(8)

⸻

Error:

e_{c_{j1}}(k)
=
y(k)-\hat{y}_{c_{j1}}(k)

(9)

⸻

6 FC Subsystem j2

Feature vector:

\sigma^{[b-1]}_{j2}(k)
=
F R
(
X_{f_{j2}}(k)V^{[b-1]}_{j2}
+
S_jX_{f_{j1}}(k)
)

⸻

Estimated output:

\hat{y}_{c_{j2}}(k)
=
\phi
(
\hat{W}_{j2}(k)
\sigma^{[b-1]}_{j2}(k)
)

(10)

⸻

Ideal output:

y(k)=
\phi
(
W^{[b]}_{j2}
\sigma^{[b-1]}_{j2}(k)
)
+
\varepsilon^{[b]}_{c_{j2}}(k)

(11)

⸻

Error:

e_{c_{j2}}(k)
=
y(k)-\hat{y}_{c_{j2}}(k)

(12)

⸻

7 Filter Weight Update

Subsystem j1

\hat{v}_{j1,i}(k+1)
=
\hat{v}_{j1,i}(k)
+
\alpha_{f_{j1}}
D_{j1,i}(k)
L_{f_{j1}}(k)
e_{f_{j1}}(k)

(13)

Where

D_{j1,i}(k)
=
X_{f_{j1}}^{T}(k)
\hat{R}_{a_{j1,i}}(k)
W_{j1}^{[b-1]T}

⸻

Subsystem j2

\hat{v}_{j2,i}(k+1)
=
\hat{v}_{j2,i}(k)
+
\alpha_{f_{j2}}
D_{j2,i}(k)
L_{f_{j2}}(k)
e_{f_{j2}}(k)

(14)

⸻

8 FC Weight Update

Subsystem j1

\hat{W}_{j1}(k+1)
=
\hat{W}_{j1}(k)
+
\alpha_{c_{j1}}
L_{c_{j1}}(k)
e_{c_{j1}}(k)
\sigma_{j1}^{[b-1]T}(k)

(15)

⸻

Subsystem j2

\hat{W}_{j2}(k+1)
=
\hat{W}_{j2}(k)
+
\alpha_{c_{j2}}
L_{c_{j2}}(k)
e_{c_{j2}}(k)
\sigma_{j2}^{[b-1]T}(k)

(16)

⸻

9 Lyapunov Function

V(k)
=
\sum_{j=1}^{n}
\left[
\sum_{i=1}^{n_f}
\frac{1}{\alpha_f}
\Delta v^T \Delta v
\right]
+
\sum_{j=1}^{n}
\left[
\frac{1}{\alpha_c}
Tr(\Delta W^T \Delta W)
\right]

(17)

⸻

Where

\Delta v_{j1,i}(k)
=
v^{[b]}_{j1,i}
-
\hat{v}_{j1,i}(k)

(19)

\Delta W_{j1}(k)
=
W^{[b]}_{j1}
-
\hat{W}_{j1}(k)

(23)

⸻

10 Convergence Condition

Define

\Delta V(k)
=
V(k+1)-V(k)

If

\Delta V(k) \le 0

then the system is stable.

⸻

11 Activation Assumption

The classifier activation function φ must satisfy

1️⃣ monotonicity

\phi_i(f-g)(f_i-g_i) \ge 0

(41)

2️⃣ bounded derivative

\phi_{jm}|f_i-g_i|
\le
|\phi_i(f-g)|
\le
\phi_{jM}|f_i-g_i|

(42)

⸻

12 Final Convergence Result

If

2L_fjm φ_jM − d_fjM L_fjM² > 0
2L_cjm φ_jM − d_cjM L_cjM² > 0

and error magnitudes satisfy the derived bounds, then

\Delta V(k) \le 0

which proves Lyapunov stability of the training system.

