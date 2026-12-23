# 缓解多速度混合训练对慢速运动肌电解码的不利影响
## 摘要

用于假肢肘关节控制的肌电解码器需要兼顾快速移动与慢速精细调整。由慢速专用训练转为多速度混合训练时，哪种方法能更好地保持慢速解码精度，尚缺乏直接的比较证据。本文提出门控时序卷积与注意力网络（GTCA-Net），利用肱二头肌和肱三头肌的表面肌电信号连续估计肘关节有符号角速度。网络通过局部时间卷积和乘性通道门控提取时序特征，利用加性注意力汇聚全窗信息，并在混合训练时采用速度分组平滑均方根误差（RMSE）损失。基于 ULTRA-MoCap 数据集中 12 名健康受试者的肘屈伸记录，我们为每名受试者独立建模，在相同测试周期上配对比较单速度专用训练与三速混合训练的解码误差。由单训转为混训时，CNN-LSTM、CNN 和 MLP 的 RMSE 平均增量均在慢速条件下最大，范围为 0.257–0.341 rad/s。GTCA-Net 的慢速 RMSE 平均增量为 0.078 rad/s，不足任一基线模型平均增量的三分之一。混训后，GTCA-Net 在慢速、常速和快速条件下的平均 RMSE 分别为 1.042、1.334 和 2.216 rad/s，均为四种模型中最低。四组消融中，以窗末特征替代全窗注意力汇聚对各档解码精度的影响最大。移除门控通道分支后，混训模型的慢速平均 RMSE 显著升高 0.129 rad/s。各消融变体与完整模型由单训转为混训时的 RMSE 增量差异均未达统计学显著性。上述离线结果表明，GTCA-Net 在兼顾常速和快速运动解码的同时，较好地保持了慢速专用模型的精度。

## 1. 引言
帮助上肢缺失者独立完成日常活动，是上肢假肢研究的重要目标[1]。控制的直观性和可靠性直接关系到假肢在日常生活中的应用[2]。Sears 和 Shaperman[3]发现，曾使用开关式肌电手的受试者在改用比例控制后，对开合速度和握力调节的评价更高。对于电动假肢肘关节，使用者既需要快速移动前臂，也需要在接近目标时减速，以减少过冲并完成小幅位置调整[4]。Sensinger 等[5]利用肱二头肌和肱三头肌的肌电信号驱动假肢肘关节，比较了比例速度控制与比例位置控制。因此，面向假肢肘关节连续调速的肌电解码器需要在不同运动节奏下准确估计屈伸方向和运动快慢。

表面肌电（surface electromyography，sEMG）信号包含支配肌肉活动的神经驱动信息[6]，通过回归模型可将其映射为连续的运动学变量[7]。在经前臂截肢者中，研究者已利用多通道 sEMG 估计腕部三个自由度的关节角度[8]。在肩肘协调运动中，多个关节的运动学变量也可由肌电信号同步估计[9,10]。在肘屈伸任务中，Raj 等[11,12]从肱二头肌肌电信号中提取积分肌电值和过零数，利用神经网络估计肘关节角位移与角速度。Hajian 和 Morin[13]则通过双路卷积网络从原始肌电信号中提取多尺度特征，同时估计肘关节角度和角速度。直接估计关节速度的方法也已用于日常活动中的多自由度假肢腕控制[14]。在对多种运动学变量的比较中，Becman 等[15]发现，多数实验条件下肌电回归模型对角速度和角加速度的预测表现优于对角度的预测。对于假肢肘关节，角速度的正负表示屈伸方向，绝对值表示运动快慢，因而可将有符号角速度用作连续比例控制的控制量。

同一关节在不同速度下运动时，肌肉激活的幅值与时序均可能发生变化。在运动幅度相同的快速肘屈伸任务中，动作时间缩短伴随着肱二头肌激活幅值增大和持续时间缩短[16]。固定幅度屈肘时，拮抗肌第二个激活成分的潜伏期与动作时间成比例[17]。伸肘时，随着动作加快，肌电活动可由肱三头肌持续激活逐渐转为主动肌、拮抗肌和主动肌依次放电的三相模式[18]。Romero Avila 和 Disselhorst-Klug[19]还观察到，健康受试者在矢状面内以不同速度屈肘时，肱二头肌和肱三头肌在肌协同中的权重随速度而变。

运动节奏的变化也会影响肌电解码精度。Tang 等[20]在一名受试者的肘屈伸记录中观察到，动作周期为 4 s 时的肘角度估计误差低于周期为 2 s 和 8 s 时的误差。为使同一模型适应多种运动节奏，研究者将不同速度下采集的肌电数据合并用于训练。在上肢外骨骼控制研究中，将多种角速度和角加速度条件下的数据纳入训练，降低了肘关节角度估计的总体误差[21]。Tully 等[22]比较了七种训练速度组合下腕手连续解码器的离线表现，发现增加训练速度的多样性有助于改善跨速度的综合表现，且收益随解码算法而异。

跨速度的平均表现难以反映各档运动的精度变化。Becman 等[23]在关节角加速度估计中发现，当测试动作的幅度或频率偏离训练条件时，归一化误差增大，且由高频转向低频时的误差增幅更大。在跑步膝角估计中，研究者将同速测试与跨速度测试分开，以考察解码器对其他跑速的适应能力[24]。对于已纳入混合训练的速度，则需将统一模型与相应速度的专用模型配对比较。Liang 等[25]发现，与按跑速分别训练相比，混合训练后自回归高斯过程模型的膝角估计平均归一化误差在四档跑速中的三档有所降低，在最低跑速下却略有上升。

对于假肢肘关节的速度控制，慢速动作尤其值得关注。缓慢调整前臂位置时，目标角速度较小，同样大小的估计误差会造成更大的相对偏差。仅凭混合训练后的慢速误差，很难判断哪种模型更能保持原有精度，因为误差较低的模型可能在慢速专用训练时就已占优。因此，有必要在相同的慢速肘屈伸动作上，考察用多速度统一模型替代慢速专用模型后，角速度估计精度如何变化。这一变化在多大程度上取决于解码方案，目前仍缺少直接证据。

不同方案在慢速精度保持上的差异，可能与模型利用肌电时序特征的方式有关。Liu 等[26]将时间卷积与通道重标定相结合，连续估计肩、肘关节角度。Lin 等[27]利用线性注意力对上肢肌电序列进行建模，并比较了不同注意力计算方式下的关节角度估计精度。下肢关节角度估计研究也探索了时间卷积、循环网络及门控单元与注意力机制的结合[28–30]。考虑到肘屈伸速度改变时肌肉激活强度、持续时间和协同模式均会变化[16–19]，我们推测，根据局部时序特征调节各通道的贡献，有助于统一模型保留对慢速解码有用的信息。训练目标也可能影响各档的解码精度。当快速试次的预测误差较大时，直接对全部样本的平方误差求平均，可能使慢速试次对总体损失的贡献相对有限。

基于上述分析，本文提出了一种面向多速度肘关节角速度肌电解码的门控时序卷积与注意力网络（GTCA-Net）。该网络通过双路卷积编码与局部时间卷积提取不同肌肉的激活特征，利用乘性门控机制自适应调节特征通道的贡献，并通过注意力机制选择性地汇聚窗口内的历史肌电信息。同时，设计了一种速度分组平滑均方根误差损失函数，以协调不同运动速度下的优化需求。本文比较 GTCA-Net 与三种基线模型由单速度训练转为多速度混合训练时的慢速解码误差增量，并评价混合训练后各模型在慢速、常速和快速条件下的解码精度。进一步通过四组消融实验，考察网络结构和训练目标对各档解码精度及误差增量的影响。

## 2. 材料与方法

### 2.1 数据来源与解码任务
本研究采用 ULTRA-MoCap 公开数据集的肘屈伸记录[31]。原研究经中佛罗里达大学伦理审查委员会批准（STUDY00006743），13 名健康成年受试者均签署书面知情同意书。受试者将上臂固定于体侧，掌心向上，以自选的慢速（Slow）、常速（Normal）和快速（Fast）反复屈伸双肘，每档记录 1 个试次。因 P01 的常速试次肌电记录不完整，本研究纳入 12 名受试者（P02–P13）的 36 个试次。

以右侧肱二头肌和肱三头肌的表面肌电信号（sEMG）为输入，连续估计右肘关节的有符号角速度，屈肘为正，伸肘为负（图 1A）。两路信号分别来自 IM EMG4 和 IM EMG5 通道，采样率为 2,000 Hz。原研究利用 OpenSim[32] 对 100 Hz 光学运动捕捉数据进行逆运动学分析，得到右肘屈曲角序列[31]。各样本的速度档由所属试次确定。

### 2.2 受试者内数据划分与样本构建
在各试次的有效运动区间内，采用 Savitzky–Golay 滤波器[33]（窗长 21 帧，三阶多项式）平滑右肘屈曲角序列。以相邻谷值为完整屈伸周期的边界，谷值检测的最小突出度为 10°，最小间隔为 0.5 s。去除首尾不完整周期后，将各试次的完整周期按时间顺序以约 6∶2∶2 的比例划入训练集、验证集和测试集。共获得 826 个完整周期，其中训练、验证和测试周期分别为 496、172 和 158 个（表 S1）。

在训练、验证和测试段内独立完成信号处理与分窗。为减弱运动伪迹和基线噪声对 sEMG 低频成分的影响[34]，对两路 sEMG 进行四阶 Butterworth 零相位带通滤波（20–450 Hz）。将屈曲角转换为弧度，采用相同窗长和阶数的 Savitzky–Golay 滤波器求一阶导数，得到角速度。按时间戳对齐两种信号后，以 200 ms 窗长、20 ms 步长截取双通道肌电窗口 $\mathbf{X}_t\in\mathbb{R}^{2\times400}$，以窗末时刻 $t$ 的角速度 $\omega_t$（rad/s）为预测目标。

为描述三档自选速度的实际差异，分别计算每名受试者各档测试段内全部窗末真实角速度的均方根。12 名受试者的均方根均随试次速度由慢至快依次增大，三档中位数分别为 2.28、3.42 和 4.86 rad/s（图 1B）。

### 2.3 单速度专用训练与多速度混合训练的配对设计
对每名受试者独立建模。单速度专用训练（单训）在每档速度下各训练一个专用模型。多速度混合训练（混训）合并三档训练集的全部窗口，训练一个统一模型。

各模型均在三档速度下测试（表 1）。固定每名受试者的慢速测试窗口，将各方法的统一模型与其慢速专用模型配对比较，评价混训后的慢速精度变化（图 1C、D）。常速和快速采用相同的配对方式。另按测试速度比较各统一模型的解码精度。

![右肘肌电采集、三档角速度均方根、完整周期划分与单训和混训的配对评价](figures/gtca_paper_fig1.png)

**图 1　多速度肘关节角速度肌电解码任务与配对评价设计**

A　右上臂肌电采集位置及屈伸方向示意。$\theta$ 为右肘屈曲角，角速度 $\omega$ 在屈肘时为正、伸肘时为负。B　12 名受试者各档测试段的窗末真实角速度均方根（RMS）。灰线连接同一受试者的三档结果，青绿色粗线连接各档中位数。C　P12 慢速试次的完整周期划分与测试段局部放大。屈曲角曲线上的圆点标记周期边界。两路肌电采用独立的幅值标尺。实线框与虚线框表示相邻的两个 200 ms 窗口，实心点与空心点分别标记对应的窗末角速度。D　对受试者 $i$ 和模型 $m$，单训与混训共用相同的慢速测试窗口和标签。两种条件下各取 5 次独立训练的 RMSE 均值，分别记为 $S_{im}$ 和 $M_{im}$。个体慢速 RMSE 增量为 $M_{im}-S_{im}$。

**表 1　单训与混训模型的测试条件及配对参照**

| 训练数据 | 慢速测试 | 常速测试 | 快速测试 |
|:---:|:---:|:---:|:---:|
| 仅慢速 | 同速单训参照 | 跨档测试 | 跨档测试 |
| 仅常速 | 跨档测试 | 同速单训参照 | 跨档测试 |
| 仅快速 | 跨档测试 | 跨档测试 | 同速单训参照 |
| 慢速、常速及快速 | 混训模型 | 混训模型 | 混训模型 |

## 2.4 GTCA-Net 网络结构

门控时序卷积与注意力网络（GTCA-Net）先对两路肌电信号进行卷积编码与融合，再通过门控时序编码器提取局部时序特征，最后利用加性注意力汇聚全窗信息，估计窗末角速度（图 2A）。时序编码器借鉴 Transformer 的位置编码与逐位置前馈变换[35]，采用 MetaFormer 的双残差结构[36]，先提取相邻时间位置的特征变化，再对各位置的特征通道进行乘性调制。网络共有 62,341 个可训练参数（表 S2）。

![GTCA-Net 从双路肌电信号到角速度预测的网络结构及训练目标](figures/gtca_paper_fig2.png)

**图 2　GTCA-Net 网络结构与训练目标**

A　双路肌电特征融合后依次经过两个时序编码块。每个块包含逐通道时间卷积和乘性通道门控，两者各有一条残差连接。网络以窗末特征为查询，通过加性注意力汇聚全窗特征，估计有符号角速度。输入波形取自图 1C 中 P12 慢速试次的第一个示例窗口（43.16–43.36 s），两路波形分别缩放。橙色柱表示该受试者的混训模型（随机种子 0）对该窗口 20 个时间位置分配的注意力权重。B　单训采用全批次均方误差，混训按试次速度分组计算平滑 RMSE 后加权求和。

### 2.4.1 双路肌电编码与局部时间卷积

经逐通道标准化后，两路肌电信号分别输入结构相同、参数独立的卷积分支。每个分支采用 8 个核长为 9 的一维卷积核，经 LeakyReLU 激活和最大池化，输出 $8\times100$ 的特征图。两路特征沿通道维拼接后，经核长为 3 的融合卷积、LeakyReLU 激活和平均池化，得到 20 个时间位置的 48 维特征。将各位置的特征线性映射至 64 维，并加上可学习的位置编码。

融合后的序列依次通过两个时序编码块。每个块的第一条残差分支沿时间维对各通道分别进行卷积。两个块的卷积核长均为 5，膨胀率 $d$ 依次为 1 和 2，以逐层扩大时间感受野。设单个编码块的输入为 $\mathbf{H}\in\mathbb{R}^{20\times64}$，第一次残差更新为

$$
\mathbf{U}=\mathbf{H}+\mathcal{D}\bigl(\mathrm{DWConv}_{5,d}(\mathrm{LayerNorm}_1(\mathbf{H}))\bigr).\tag{1}
$$

其中，$\mathrm{DWConv}_{5,d}$ 表示逐通道膨胀时间卷积，两端各填充 $2d$ 个零以保持序列长度。$\mathrm{LayerNorm}$ 表示沿特征维的层归一化，$\mathcal{D}$ 表示训练时失活概率为 0.2 的 Dropout 操作。

### 2.4.2 乘性通道门控

为根据局部肌肉激活模式调节各特征通道的响应，时序编码块的第二条残差分支采用基于 GELU 的门控线性单元（GEGLU）[37]。设 $\mathbf{u}_i\in\mathbb{R}^{64}$ 为第一次残差更新后第 $i$ 个位置的特征向量。对其进行层归一化与线性投影，将 256 维输出沿通道维等分为内容向量 $\mathbf{v}_i$ 和门控向量 $\mathbf{g}_i$。

$$
(\mathbf{v}_i,\mathbf{g}_i)=\mathrm{Split}\bigl(\mathbf{W}_1\mathrm{LayerNorm}_2(\mathbf{u}_i)+\mathbf{b}_1\bigr),\qquad\mathbf{v}_i,\mathbf{g}_i\in\mathbb{R}^{128}.\tag{2}
$$

对门控向量施加 GELU 激活，将所得系数与内容向量逐元素相乘。将调制后的特征投影回 64 维，与 $\mathbf{u}_i$ 相加得到编码块输出 $\mathbf{y}_i$。

$$
\mathbf{m}_i=\mathbf{v}_i\odot\mathrm{GELU}(\mathbf{g}_i),\tag{3}
$$

$$
\mathbf{y}_i=\mathbf{u}_i+\mathcal{D}\bigl(\mathbf{W}_2\mathcal{D}(\mathbf{m}_i)+\mathbf{b}_2\bigr).\tag{4}
$$

其中，$\mathbf{W}_1\in\mathbb{R}^{256\times64}$，$\mathbf{W}_2\in\mathbb{R}^{64\times128}$，$\mathbf{b}_1$ 和 $\mathbf{b}_2$ 为相应偏置，$\odot$ 表示逐元素乘法。同一编码块内，各时间位置共享投影参数，并根据各自的局部特征生成 128 个调制系数。式（3）中，$\mathrm{GELU}(x)=x\Phi(x)$，$\Phi$ 为标准正态分布的累积分布函数。该门控允许对内容特征进行衰减、放大或符号反转。

### 2.4.3 全窗加性注意力汇聚与角速度回归

加性注意力[38]已用于从肌电序列估计关节角度[29]。为估计窗末角速度，GTCA-Net 以窗末特征为查询，对窗口内各时间位置的特征加权。设第二个编码块的输出为 $(\mathbf{z}_1,\ldots,\mathbf{z}_T)$，其中 $T=20$，$\mathbf{z}_i\in\mathbb{R}^{64}$。将窗末特征投影为查询向量 $\mathbf{q}_t$，将全部时间位置的特征分别投影为键向量 $\mathbf{k}_i$，计算注意力得分 $e_i$。

$$
\mathbf{q}_t=\mathbf{W}_q\mathbf{z}_T,\qquad \mathbf{k}_i=\mathbf{W}_k\mathbf{z}_i+\mathbf{b}_k,\tag{5}
$$

$$
e_i=\mathbf{w}_a^\top\tanh(\mathbf{k}_i+\mathbf{q}_t)+\beta_i.\tag{6}
$$

其中，$\mathbf{W}_q,\mathbf{W}_k\in\mathbb{R}^{16\times64}$，$\mathbf{b}_k,\mathbf{w}_a\in\mathbb{R}^{16}$，$\beta_i$ 为第 $i$ 个位置的可学习偏置，初始值为 0。该项使模型能在内容匹配得分的基础上学习对不同时间位置的偏好。沿时间维对得分进行 Softmax 归一化，再以所得权重对各位置的 64 维编码特征加权求和。

$$
\alpha_i=\frac{\exp(e_i)}{\sum_{j=1}^{T}\exp(e_j)},\qquad \mathbf{c}_t=\sum_{i=1}^{T}\alpha_i\mathbf{z}_i.\tag{7}
$$

回归头将全窗特征 $\mathbf{c}_t$ 映射为 32 维隐向量 $\mathbf{h}_t$，经 Dropout 和线性变换后乘以目标尺度因子 $s_\omega$，得到窗末右肘有符号角速度预测值 $\hat{\omega}_t$（rad/s）。尺度因子 $s_\omega$ 的默认值为 $100\pi/180\,\mathrm{rad/s}$。

$$
\mathbf{h}_t=\mathrm{GELU}\bigl(\mathbf{W}_3\mathrm{LayerNorm}(\mathbf{c}_t)+\mathbf{b}_3\bigr),\qquad \hat{\omega}_t=s_\omega\bigl(\mathbf{w}_4^\top\mathcal{D}(\mathbf{h}_t)+b_4\bigr).\tag{8}
$$

## 2.5 速度分组平滑 RMSE 损失函数

记第 $i$ 个样本的角速度预测误差为 $r_i=\hat{\omega}_i-\omega_i$。训练时，采用固定的角速度尺度 $q=1.745329252\,\mathrm{rad/s}$ 对误差进行归一化。单训时，GTCA-Net 采用全批次均方误差（MSE）作为损失函数。对于混训批次，将 $N$ 个样本按试次速度分为慢速、常速和快速三组，记为 $\mathcal{G}=\{\mathrm{S},\mathrm{N},\mathrm{F}\}$。设第 $g$ 组含 $N_g$ 个样本，索引集合为 $\mathcal{B}_g$，归一化前的均方根误差（RMSE）为 $R_g$，则全批次 MSE 可分解为

$$
\mathcal{L}_{\mathrm{MSE}}=\frac{1}{N}\sum_{i=1}^{N}\left(\frac{r_i}{q}\right)^2=\frac{1}{q^2}\sum_{g\in\mathcal{G}}\frac{N_g}{N}R_g^2.\tag{9}
$$

各组对全批次 MSE 的贡献取决于样本占比和组内 RMSE 的平方。当各组样本数相近而快速组的 RMSE 较大时，慢速组对总体损失的贡献相对较小。

为减弱组间误差尺度差异的影响，GTCA-Net 在混训时采用速度分组平滑 RMSE 损失（图 2B）。首先计算各组的归一化均方误差

$$
M_g=\frac{1}{N_g}\sum_{i\in\mathcal{B}_g}\left(\frac{r_i}{q}\right)^2=\frac{R_g^2}{q^2}.\tag{10}
$$

随后分别计算各组的平滑 RMSE，并按固定权重求和，得到混训损失

$$
\mathcal{L}_{\mathrm{GTCA}}=\sum_{g\in\mathcal{G}}w_g\left(\sqrt{M_g+\varepsilon^2}-\varepsilon\right).\tag{11}
$$

慢速、常速和快速组的权重 $w_{\mathrm S}$、$w_{\mathrm N}$ 和 $w_{\mathrm F}$ 分别为 0.30、0.42 和 0.28。平滑尺度为 $\delta=0.15\,\mathrm{rad/s}$，对应的无量纲平滑系数为 $\varepsilon=\delta/q\approx0.08594$。减去常数 $\varepsilon$ 使组内误差为零时该组损失为零，且不改变梯度。

对于样本 $i\in\mathcal{B}_g$，混训损失对预测角速度的偏导数为

$$
\frac{\partial\mathcal{L}_{\mathrm{GTCA}}}{\partial\hat{\omega}_i}=\frac{w_g r_i}{N_g q^2\sqrt{M_g+\varepsilon^2}}=\frac{w_g}{N_g q}\frac{r_i}{\sqrt{R_g^2+\delta^2}}.\tag{12}
$$

记 $\hat{\boldsymbol{\omega}}_g$ 为第 $g$ 组所有样本的预测角速度向量。全批次 MSE 与速度分组平滑 RMSE 对该向量的梯度二范数分别为

$$
\Vert \nabla_{\hat{\boldsymbol{\omega}}_g}\mathcal{L}_{\mathrm{MSE}}\Vert_2=\frac{2\sqrt{N_g}}{Nq^2}R_g,\qquad \Vert \nabla_{\hat{\boldsymbol{\omega}}_g}\mathcal{L}_{\mathrm{GTCA}}\Vert_2=\frac{w_g}{q\sqrt{N_g}}\frac{R_g}{\sqrt{R_g^2+\delta^2}}.\tag{13}
$$

在批次组成固定时，全批次 MSE 对各组预测值的梯度范数随 $R_g$ 线性增大。采用分组损失后，当 $R_g$ 远大于 $\delta$ 时，梯度范数趋近于 $w_g/(q\sqrt{N_g})$，从而减弱组间误差尺度差异对输出梯度的影响。当 $R_g$ 接近零时，平滑项使式（12）的分母保持为正，该组的梯度范数随之趋于零。

## 2.6 基线模型、消融实验与训练设置

### 2.6.1 基线模型

选取 CNN-LSTM、CNN 和多层感知机（MLP）作为基线（表 2）。卷积与长短期记忆网络（LSTM）的组合已用于下肢多关节角度的连续估计[39]。本文的 CNN-LSTM 用 LSTM 编码卷积特征序列。CNN 采用多层时间卷积，参数量与 GTCA-Net 相近。参考腕部连续肌电回归中使用的 MLP[7]，本文以时域特征作为该模型的输入。分别计算两路肌电的整窗均方根值（RMS）、平均绝对值（MAV）和波形长度（WL）[40]，拼接为六维向量。

两种卷积基线均采用第 2.4.1 节所述的双路独立卷积、LeakyReLU 激活和最大池化，随后直接沿时间轴进行核长和步长均为 5 的平均池化，得到 $8\times2\times20$ 的特征张量（特征通道 × 肌肉 × 时间位置）。在后续时间卷积中，两路肌电特征共享卷积核。

**表 2　基线模型与 GTCA-Net 的结构及可训练参数量**

| 模型 | 主要结构 | 回归方式 | 参数量 |
|---|---|---|---:|
| CNN-LSTM | 卷积 8 → 32 → 32，每层后接最大池化。将长度为 5 的 64 维特征序列输入三层单向 LSTM，隐藏维度为 64 | 末步输出经 Dropout 后接 64 → 32 → ReLU → 1 | 117,537 |
| CNN | 卷积 8 → 32 → 64 → 32，第 1、3 层后接最大池化，展平为 320 维向量 | 320 → 32 → ReLU → Dropout → 1 | 62,817 |
| MLP | 六维时域特征，两个 ReLU 隐藏层 | 6 → 64 → 32 → 1 | 2,561 |
| GTCA-Net | 双路卷积、门控时序编码、全窗注意力 | 见第 2.4 节 | 62,341 |

注　两种卷积基线在平均池化后均采用 1 × 12 卷积，步长为 1，时间轴左、右分别补零 5 和 6 个位置，每层卷积后接 ReLU。表中最大池化窗口为 1 × 2，时间步长为 2。Dropout 的失活概率为 0.2。

### 2.6.2 消融实验

以完整 GTCA-Net（Full）为参照，设置四组消融实验，分别考察双路肌电编码与局部时间卷积的联合作用、门控通道分支、全窗注意力汇聚及混训损失对解码精度的影响（表 3）。A1–A3 均进行各档单训和三速混训。A4 保留完整网络和速度均衡采样方式，仅替换混训损失，与 Full 共用各档单训模型。

**表 3　GTCA-Net 消融变体及其相对于完整模型的改动**

| 编号 | 考察对象 | 相对 Full 的改动 | 参数量 |
|:---:|---|---|---:|
| A1 | 双路肌电编码与局部时间卷积 | 首层两个 1 → 8 独立卷积分支改为一个 2 → 16 联合卷积，核长仍为 9。两个编码块的逐通道卷积核长均由 5 改为 1 | 61,973 |
| A2 | 门控通道分支 | 移除两个编码块中通道分支的层归一化、GEGLU、输出投影及 Dropout，直接以式（1）的时间卷积残差更新结果作为各块输出 | 12,293 |
| A3 | 全窗注意力汇聚 | 移除加性注意力，仅将第二个编码块第 20 个位置的特征输入回归头 | 60,241 |
| A4 | 速度分组平滑 RMSE 损失 | 混训改用全批次归一化残差的 MSE | 62,341 |

为区分各项设计对解码精度和慢速精度保持的影响，先在相同训练与测试条件下比较各变体与 Full 的解码误差，再比较两者由同速单训转为三速混训时的 RMSE 增量。

### 2.6.3 训练设置与模型选择

以波形为输入的模型按肌电通道标准化，MLP 按时域特征逐一标准化。均值和标准差仅由当前受试者在相应训练条件下的训练数据估计，并固定用于验证和测试。单训时采用相应速度档的统计量，混训时以三档均值的算术平均值作为共同均值。计算混训标准差时，先分别计算各档样本相对于共同均值的均方偏差，再对三档均方偏差取算术平均并开方。

每批有放回地抽取 64 个训练样本。单训时全部样本均来自相应速度档。混训时从三档各抽取 21 个样本，剩余 1 个样本的来源在三档间逐批轮换。

各模型均从随机初始化开始，采用 Adam 优化器以固定学习率更新 5,000 步。对每名受试者的每种训练配置，使用随机种子 0、1、2、3 和 4 各训练一次。各模型的学习率、梯度范数上限和训练损失见表 4。

**表 4　模型优化参数与训练目标**

| 模型 | 学习率 | 梯度范数上限 | 单训损失 | 混训损失 |
|---|:---:|:---:|:---:|:---:|
| MLP | 0.001 | 不裁剪 | MSE | MSE |
| CNN-LSTM、CNN | 0.000148 | 1 | MSE | MSE |
| Full、A1–A3 | 0.000148 | 1 | MSE | 速度分组平滑 RMSE |
| A4 | 0.000148 | 1 | 共用 Full 模型 | MSE |

注　MSE 与速度分组平滑 RMSE 分别按式（9）和式（11）计算。

每更新 50 步，按速度档分别计算验证集 MSE，角速度残差 $r_i$ 以 rad/s 表示。设 $\mathcal{T}$ 为训练速度档集合，$\mathcal{V}_g$ 为速度档 $g$ 的验证样本集合，则模型选择指标为

$$
J_{\mathrm{val}}=\frac{1}{\lvert\mathcal{T}\rvert}\sum_{g\in\mathcal{T}}\frac{1}{\lvert\mathcal{V}_g\rvert}\sum_{i\in\mathcal{V}_g}r_i^2.\tag{14}
$$

单训时仅使用相应速度档的验证 MSE，混训时三个速度档各占 $1/3$。每次训练选取 $J_{\mathrm{val}}$ 最小的模型检查点用于测试。

## 2.7 评价指标与统计分析

### 2.7.1 解码性能评价

以右肘角速度的 RMSE（rad/s）为主要评价指标，同时报告归一化均方根误差（NRMSE）和决定系数（$R^2$）。为比较不同运动速度下的相对误差，采用相应测试段真实角速度的均方根对 RMSE 进行归一化。设测试段包含 $n$ 个窗口，第 $j$ 个窗口的预测误差为 $r_j$，真实角速度的均值为 $\overline{\omega}$，则

$$
\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{j=1}^{n}r_j^2},\qquad \mathrm{NRMSE}=\frac{\mathrm{RMSE}}{\sqrt{\frac{1}{n}\sum_{j=1}^{n}\omega_j^2}},\qquad R^2=1-\frac{\sum_{j=1}^{n}r_j^2}{\sum_{j=1}^{n}(\omega_j-\overline{\omega})^2}.\tag{15}
$$

各项指标均在每名受试者相应速度的全部测试窗口上计算。对每个模型和每种训练条件，先在受试者内对 5 次独立训练的指标取均值，再对 12 名受试者等权平均。

以混训相对于同速单训的 RMSE 增量衡量各档解码精度的变化，重点考察慢速运动。对于给定的测试速度，记 $S_{im}$ 和 $M_{im}$ 分别为受试者 $i$ 使用模型 $m$ 在同速单训和三速混训下的 RMSE。对照模型 $b$ 与 GTCA-Net 的 RMSE 增量之差为

$$
C_{ib}=(M_{ib}-S_{ib})-(M_{i,\mathrm{GTCA}}-S_{i,\mathrm{GTCA}}).\tag{16}
$$

当 $C_{ib}>0$ 时，GTCA-Net 从单训转为混训后的 RMSE 增量小于对照模型。

### 2.7.2 统计分析

以受试者为配对单位，采用精确 Wilcoxon 符号秩检验[41]比较模型间的解码精度及 RMSE 增量。GTCA-Net 与基线模型的比较采用单侧检验，备择假设分别为 GTCA-Net 在相同训练和测试条件下的解码精度更高，以及从单训转为混训时的 RMSE 增量更小。对增量差另行开展双侧敏感性分析。消融实验还比较各变体与 Full 的个体 RMSE 相对变化率，计算方法见式（S1）。各项消融比较均采用双侧检验。

采用 Holm 法[42]校正多重比较（表 S3），以校正后 $p<0.05$ 为显著性标准。以受试者为单位进行 10,000 次配对自助重采样[43]，采用百分位法估计各模型指标均值及模型间配对差均值的逐项 95% 置信区间。模型开发阶段曾参考测试集表现筛选网络结构、损失函数和部分对照方案，因此统计结果作为探索性证据。

## 3. 结果
## 3.1 单训与混训下的解码精度变化

由同速单训转为三速混训后，MLP、CNN 和 CNN-LSTM 的平均 RMSE 增幅均随测试速度升高而减小（图 3A）。三种基线模型的增幅在慢速下最大，为 21.86%–30.52%，在常速和快速下分别为 8.89%–9.68% 和 1.11%–5.41%。GTCA-Net 的增幅则随测试速度升高而略有增加，慢速、常速和快速下分别为 8.05%、8.75% 和 9.84%。

三种基线模型的 RMSE 平均增量也在慢速条件下最大，为 0.257–0.341 rad/s（图 3B）。GTCA-Net 的慢速平均增量为 0.078 rad/s，不足任一基线模型的三分之一。单训时，GTCA-Net 的慢速平均 RMSE 比三种基线模型低 0.153–0.209 rad/s，混训后这一差距扩大至 0.373–0.417 rad/s。快速条件下，GTCA-Net 的 RMSE 平均增量为 0.199 rad/s，高于三种基线模型的 0.026–0.147 rad/s，但其混训后的平均 RMSE 仍为四种模型中最低。

![三种基线模型的 RMSE 增幅随测试速度升高而减小，GTCA-Net 的增幅略有增加。下方哑铃图比较各档单训和混训的平均 RMSE。](figures/gtca_paper_fig3.png)

**图 3　三档速度下单训与混训的角速度解码误差及相对增幅**

A　三速混训相对于同速单训的 RMSE 组均值增幅。折线连接同一模型在慢速、常速和快速下的结果。百分比按式（S1）以未舍入的均值计算，保留一位小数。常速处标注四种模型增幅的最小值和最大值。B　空心点和实心点分别表示同速单训和三速混训下 12 名受试者的平均 RMSE。竖线上方的数值为 RMSE 平均增量（rad/s），以混训均值减去单训均值，差值保留三位小数。三档速度的纵轴起点不同，每格均为 0.2 rad/s。

在 12 名受试者中，GTCA-Net 的慢速 RMSE 增量均小于 CNN-LSTM，平均低 0.264 rad/s（Holm 校正后 *p* = 0.00220）。与 MLP 相比，11 人的增量较小，平均低 0.217 rad/s（校正后 *p* = 0.00391）。与 CNN 相比，10 人的增量较小，平均低 0.179 rad/s，差异未达统计学显著性（校正后 *p* = 0.14868）。

由慢速单训转为三速混训后，12 名受试者中有 9 人在三种基线模型上的慢速 RMSE 均升高。GTCA-Net 在单训和混训下的慢速平均 RMSE 分别为 0.965 和 1.042 rad/s，均为四种模型中最低（图 3B）。其 RMSE 相对变化率存在个体差异，范围为 −19.80% 至 +180.31%（图 S1）。

图 4 以同一慢速测试段为例，展示了四种模型在两种训练条件下的角速度预测轨迹。GTCA-Net 的单训与混训曲线整体接近，均较准确地再现了约 2.9 s 处的角速度正峰值（图 4A）。两条预测曲线随后均早于实测曲线回落，至约 3.3 s 时，两种预测值与实测值均接近零。

同一时刻，CNN-LSTM、CNN 和 MLP 的单训与混训曲线明显分离（图 4B–D）。三种基线模型在混训后均高估了角速度，预测误差均大于各自的单训误差。

![同一慢速测试段的真实角速度及四种模型在慢速单训和三速混训下的预测曲线](figures/gtca_paper_fig4.png)

**图 4　慢速肘屈伸过程中四种模型在单训与混训下的角速度预测轨迹**

A–D 依次为 GTCA-Net、CNN-LSTM、CNN 和 MLP。深灰色实线表示真实角速度，橙色虚线和蓝色实线分别表示慢速单训和三速混训的预测值。各条预测曲线均取自随机种子为 1 的单次训练结果。四个面板共用同一慢速测试段，以首个测试窗口的窗末时刻为时间零点。

## 3.2 三速混训下各模型的角速度解码性能

三速混训后，GTCA-Net 在三档速度下均取得四种模型中最低的平均 RMSE 和 NRMSE，以及最高的平均 R²（图 5）。在慢速、常速和快速测试集上，GTCA-Net 的平均 RMSE 分别为 1.042、1.334 和 2.216 rad/s，较各档平均 RMSE 最低的基线模型（依次为 MLP、CNN 和 CNN-LSTM）分别低 0.373、0.283 和 0.156 rad/s（图 5A）。

GTCA-Net 与各基线模型的平均 R² 差距均在慢速条件下最大。在慢速测试集上，GTCA-Net 的平均 R² 为 0.635，较三种基线模型高 0.232–0.307。其平均 NRMSE 为 0.549，低于三种基线模型的 0.724–0.757（图 5B、C）。经 Holm 校正，GTCA-Net 的三项指标在慢速和常速条件下均显著优于三种基线模型（均 *p* < 0.01），在快速条件下均显著优于 CNN 和 MLP（均 *p* < 0.05）。快速条件下，GTCA-Net 与 CNN-LSTM 的三项指标差异均未达统计学显著性。各训练与测试速度组合的平均 NRMSE 见图 S2。

![四种模型在三档速度下的混训 RMSE、NRMSE 和决定系数](figures/gtca_paper_fig5.png)

**图 5　三速混训下四种模型的右肘角速度解码性能**

A　RMSE（rad/s）。B　NRMSE。C　决定系数 R²。各子图从左至右依次为慢速、常速和快速测试试次。柱高表示 12 名受试者的等权均值，误差棒表示以受试者为单位进行自助重采样所得的逐项 95% 置信区间。箭头表示指标改善的方向。括号连接同一测试速度下的基线模型与 GTCA-Net。单侧配对 Wilcoxon 符号秩检验经 Holm 校正后，\* 表示 *p* < 0.05，\*\* 表示 *p* < 0.01，ns 表示差异未达统计学显著性（*p* ≥ 0.05）。

## 3.3 网络结构与损失函数的消融结果

三速混训后，完整 GTCA-Net（Full）在慢速和常速测试集上的平均 RMSE 和 NRMSE 均为五种配置中最低（表 5）。四组消融中，以窗末特征替代全窗注意力汇聚（A3）对解码精度的影响最大。与 Full 相比，A3 在慢速、常速和快速测试集上的平均 RMSE 分别升高 0.451、0.426 和 0.686 rad/s，三档速度下的 NRMSE 均升高，R² 均降低（9 项比较经 Holm 校正后均 *p* < 0.01）。

**表 5　三速混训下完整 GTCA-Net 与四个消融变体的右肘角速度解码性能**

<table>
  <thead>
    <tr>
      <th rowspan="2" scope="col">配置</th>
      <th rowspan="2" scope="col">消融设置</th>
      <th colspan="3" scope="colgroup">慢速</th>
      <th colspan="3" scope="colgroup">常速</th>
      <th colspan="3" scope="colgroup">快速</th>
    </tr>
    <tr>
      <th>RMSE</th><th>NRMSE</th><th>R²</th>
      <th>RMSE</th><th>NRMSE</th><th>R²</th>
      <th>RMSE</th><th>NRMSE</th><th>R²</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th scope="row">Full</th><td>完整模型</td>
      <td><strong>1.042</strong></td><td><strong>0.549</strong></td><td><strong>0.635</strong></td>
      <td><strong>1.334</strong></td><td><strong>0.433</strong></td><td>0.792</td>
      <td>2.216</td><td>0.457</td><td>0.776</td>
    </tr>
    <tr>
      <th scope="row">A1</th><td>改用联合卷积并缩短局部卷积核</td>
      <td>1.181</td><td>0.606</td><td>0.583</td>
      <td>1.416</td><td>0.459</td><td>0.774</td>
      <td>2.506</td><td>0.518</td><td>0.711</td>
    </tr>
    <tr>
      <th scope="row">A2</th><td>移除门控通道分支</td>
      <td>1.171</td><td>0.609</td><td>0.567</td>
      <td>1.344</td><td>0.437</td><td><strong>0.793</strong></td>
      <td>2.348</td><td>0.486</td><td>0.746</td>
    </tr>
    <tr>
      <th scope="row">A3</th><td>仅使用窗末特征</td>
      <td>1.494</td><td>0.746</td><td>0.394</td>
      <td>1.759</td><td>0.558</td><td>0.677</td>
      <td>2.902</td><td>0.600</td><td>0.624</td>
    </tr>
    <tr>
      <th scope="row">A4</th><td>改用全批次 MSE 损失</td>
      <td>1.091</td><td>0.576</td><td>0.599</td>
      <td>1.376</td><td>0.449</td><td>0.779</td>
      <td><strong>2.175</strong></td><td><strong>0.449</strong></td><td><strong>0.781</strong></td>
    </tr>
  </tbody>
</table>

注　各项指标先在每名受试者内对 5 次独立训练取均值，再对 12 名受试者等权平均。RMSE 的单位为 rad/s。加粗数值表示各列最低的 RMSE、最低的 NRMSE 或最高的 R²。消融设置详见表 3。

首层改用联合卷积并将两个编码块的逐通道卷积核长由 5 缩短至 1（A1）后，快速测试集上的平均 RMSE 和 NRMSE 分别较 Full 升高 0.289 rad/s 和 0.061，平均 R² 降低 0.065（三项比较经 Holm 校正后均 *p* < 0.05）。慢速和常速下的三项指标差异均未达统计学显著性。

移除门控通道分支（A2）后，12 名受试者中有 11 人的慢速 RMSE 升高，平均升高 0.129 rad/s（95% 置信区间为 0.067–0.191 rad/s，Holm 校正后 *p* = 0.03906）。快速 RMSE 的平均升幅与慢速接近，为 0.132 rad/s，但差异未达统计学显著性（校正后 *p* = 0.09668）。

改用全批次 MSE 损失（A4）后，慢速和常速的平均 RMSE 分别较 Full 升高 0.048 和 0.042 rad/s，快速则降低 0.042 rad/s。A4 在快速测试集上取得了最低的平均 RMSE 和 NRMSE 以及最高的平均 R²。经 Holm 校正，A4 与 Full 在三档速度下的各项差异均未达统计学显著性。

由同速单训转为三速混训时，四个变体与 Full 在各档速度下的 RMSE 增量及个体相对变化率差异经 Holm 校正后均未达统计学显著性。单训 RMSE 及转为混训后的变化见表 S4。

# 4 讨论

本研究发现，在用三速统一模型替代慢速专用模型估计肘关节角速度时，GTCA-Net 能够较好地保持慢速解码精度。由同速单训转为三速混训后，GTCA-Net 的慢速 RMSE 平均增量不足任一基线模型的三分之一，其在慢速单训时已有的精度优势进一步扩大。三速混训后，GTCA-Net 在慢速、常速和快速条件下的平均 RMSE 均为四种模型中最低。

## 4.1 多速度混合训练下的慢速解码精度保持

训练数据的采集方式与动作组成都会影响肌电解码表现。Tully 等[44]发现，在双侧同步运动中利用对侧手的运动学记录生成训练标签，比要求受试者模仿预设动作更能准确反映手部姿态的变化。Paskett 等[45]在假肢移夹任务中发现，将腕手组合动作纳入训练可提高任务完成速度和准确性。本研究将训练数据的速度覆盖范围从单档扩展至三档，并固定同一受试者的测试周期。对于 GTCA-Net，混训时还采用了速度分组损失，因而单训与混训的误差差值反映了训练数据与损失函数共同改变后的结果。

扩大训练速度的覆盖范围有助于改善多种运动条件下的综合解码表现[21,22]，但各档精度的变化方向可能不同[25]。本研究在相同测试周期上比较了多种解码方案。三种基线模型的单训 RMSE 均以慢速最低，因此相同的误差增量在慢速条件下对应更大的相对增幅。按 RMSE 平均增量比较，三种基线模型仍以慢速增量最大，而 GTCA-Net 以慢速增量最小（图 3B）。

单训与混训的配对比较揭示了 GTCA-Net 慢速解码优势的两个来源。三速混训后，GTCA-Net 的慢速平均 RMSE 比 CNN-LSTM 低 0.417 rad/s。其中，单训时已有的差距为 0.153 rad/s，转为混训后又扩大了 0.264 rad/s（图 3B）。消融实验中，A1 的慢速平均 RMSE 由单训时的 1.226 rad/s 降至混训后的 1.181 rad/s，仍高于完整模型混训后的 1.042 rad/s（表 5、表 S4）。因此，评价统一模型的慢速解码能力，既要考察由单训转为混训时的误差变化，也要考虑慢速专用模型原有的解码精度。

## 4.2 门控时序编码与全窗信息汇聚的作用

移除门控通道分支后，慢速混训和快速单训的 RMSE 均显著增大（表 5、表 S4）。在肘屈伸过程中，运动节奏的变化既会影响单块肌肉的激活幅值和持续时间[16]，也会改变主动肌与拮抗肌的激活时序及协同关系[17–19]。已有研究通过通道重标定提取肩肘运动的肌电特征[26]，或将门控线性单元与注意力机制结合用于膝关节角度预测[30]。GTCA-Net 根据各时间位置的局部时序特征生成门控系数，使同一通道对角速度估计的贡献可随其他通道的响应而改变。这一机制可能有助于表征不同运动节奏下的肌肉激活模式。

要判断门控通道分支能否缓解混训带来的慢速精度损失，还需考虑该分支对慢速单训精度的影响。移除该分支后，慢速单训和混训的平均 RMSE 分别升高 0.034 和 0.129 rad/s。由单训转为混训时，两种模型的慢速 RMSE 增量相差 0.095 rad/s，差异经多重比较校正后未达统计学显著性。此外，A2 同时移除了通道映射与乘性门控，可训练参数量减少了 80.3%。因此，现有结果支持门控通道分支整体有助于提高慢速混训精度，尚难单独确定乘性门控对慢速精度保持的贡献。

肌电序列中较早时刻的激活信息也可能有助于估计窗末的关节运动状态。Wang 等[46]在抓握任务中发现，引入注意力机制后，LSTM 对手指运动学变量的在线估计误差有所降低。本研究中，A1 同时改变了两路肌电信号的编码方式和时序编码块的局部感受野，其快速单训和混训误差均显著升高，反映了双路独立编码与局部时间卷积的联合作用。A3 保留了这两项设计，但仅读取窗末特征，在两种训练方式下各档解码精度均显著下降。完整模型以窗末特征为查询，使窗口内较早时刻的编码特征也能直接参与角速度估计。由于 A3 同时改变了参与汇聚的时间范围和特征加权方式，两者各自对解码精度的贡献仍需进一步区分。

## 4.3 速度分组损失与不同速度下的误差权衡

由式（13）可知，在各组样本数固定时，全批次 MSE 对各组预测值的梯度范数随组内 RMSE 线性增大。采用速度分组平滑 RMSE 损失后，随着组内 RMSE 增大，该组的输出梯度范数逐渐趋于上限，从而减弱了误差尺度对输出梯度的影响。

在网络结构和采样方式相同的条件下，与采用全批次 MSE 的 A4 相比，完整模型在慢速和常速条件下的平均 RMSE 较低，在快速条件下则略高（表 5）。慢速与快速的平均 RMSE 变化幅度接近，但按各档真实角速度的均方根归一化后，慢速平均 NRMSE 降低了 0.027，快速则升高了 0.008。上述变化提示两种损失函数对不同速度下解码误差的影响可能存在差异，但各档精度差异经 Holm 校正后均未达统计学显著性。

## 4.4 对肌电假肢控制的启示与研究局限

为电动假肢肘关节选择速度解码器时，可以慢速专用模型为参照，评价统一模型在兼顾快速运动时能否保持慢速解码精度。慢速精度的改善能否转化为更准确的假肢定位，还取决于使用者与解码器之间的闭环交互。Tully 等[22]发现，训练速度对虚拟假肢目标跟踪和快速接物任务的影响随任务和解码算法而异。Jiang 等[47]则发现，三种算法对手部运动学变量的离线估计精度虽有差异，在线目标任务的表现却较为接近。此外，肌电控制器的分析窗长会影响可用信息量和控制延迟[48]。本研究采用 200 ms 窗长和零相位滤波，后续需采用因果滤波处理实时肌电信号，并测量从信号采集到假肢响应的总延迟。

本研究基于 12 名健康受试者的单自由度肘屈伸数据开展受试者内离线评价，每名受试者在每档速度下仅记录一个试次。由于模型开发阶段曾参考测试集表现，当前统计结果具有探索性。已有研究考察了臂位变化、重新穿戴和跨日使用对肌电控制鲁棒性的影响[49,50]。将既往校准数据纳入后续训练也可能改善跨日表现[51]。因此，后续可先固定模型和训练方案，在独立采集的跨日数据上复验主要发现，再单独评价重新校准带来的变化。

将健康受试者的结果推广至上肢截肢者，还需考虑残肢肌电信号的来源及可用通道。Sartori 等[52]在一名接受靶向肌肉神经再支配术的经肱骨截肢者中记录高密度残肢肌电，估计了包括肘屈伸在内的四自由度幻肢运动。本研究仅采用肱二头肌和肱三头肌两路肌电，需进一步验证截肢者能否利用少量残肢肌电通道稳定地调节假肢肘关节速度。

本研究按试次划分运动速度，慢速结果反映完整屈伸周期的解码表现，尚未单独评价同一动作中的减速与终点调整阶段。经肱骨截肢者的假肢到达实验表明，两种控制方式均能达到生理范围内的定位精度，躯干代偿程度却有差异[53]。在健康受试者的虚拟取放任务中，协同控制缩短了完成时间，躯干代偿则未见显著变化[54]。因此，可将躯干位移作为任务完成时间和终点误差之外的功能评价指标[55]。

后续可借鉴假手力匹配任务中评价速度与准确性权衡的方法[56]，结合肌电速度控制下的目标获取任务[57]，邀请上肢截肢者在闭环控制下完成连续变速的到达动作。在任务完成时间相近的条件下比较目标过冲量、终点定位误差和躯干位移，可检验慢速解码精度的改善能否转化为更准确的假肢定位。此后可逐步拓展至不同负载和多自由度任务。


## 5. 结论
本研究提出门控时序卷积与注意力网络（GTCA-Net），利用肱二头肌和肱三头肌的表面肌电信号连续估计肘关节有符号角速度。对 12 名健康受试者的离线配对分析表明，由同速单训转为三速混训时，三种基线模型的 RMSE 平均增量均在慢速条件下最大。GTCA-Net 的慢速 RMSE 平均增量为 0.078 rad/s，低于三种基线模型的 0.257–0.341 rad/s。三速混训后，GTCA-Net 在慢速、常速和快速条件下的平均 RMSE 均为四种模型中最低。消融结果表明，全窗注意力汇聚有助于提高三档速度下的解码精度，门控通道分支有助于降低慢速混训和快速单训时的解码误差。四个变体与完整模型的 RMSE 增量差异经校正后均未达统计学显著性，尚难将完整模型在慢速精度保持上的优势归因于某一项设计。上述结果为采用同一肌电解码器兼顾假肢肘关节的快速移动与慢速精细调整提供了离线实验依据。

## 参考文献

[1] Resnik L, Borgia M, Cancio J, et al. [Dexterity, activity performance, disability, quality of life, and independence in upper limb Veteran prosthesis users: a normative study](https://doi.org/10.1080/09638288.2020.1829106). Disability and Rehabilitation, 2022, 44(11): 2470–2481.

[2] Jiang N, Chen C, He J, et al. [Bio-robotics research for non-invasive myoelectric neural interfaces for upper-limb prosthetic control: a 10-year perspective review](https://doi.org/10.1093/nsr/nwad048). National Science Review, 2023, 10(5): nwad048.

[3] Sears HH, Shaperman J. [Proportional myoelectric hand control: an evaluation](https://doi.org/10.1097/00002060-199102000-00005). American Journal of Physical Medicine & Rehabilitation, 1991, 70(1): 20–28.

[4] Heckathorne CW. [Upper-Limb Prosthetics: Components for Adult Externally Powered Systems](https://www.oandplibrary.org/alp/chap06-03.asp). In: Bowker JH, Michael JW, eds. Atlas of Limb Prosthetics: Surgical, Prosthetic, and Rehabilitation Principles. 2nd ed. St. Louis: Mosby-Year Book, 1992, Ch. 6C.

[5] Sensinger JW, ff Weir RF. [User-modulated impedance control of a prosthetic elbow in unconstrained, perturbed motion](https://doi.org/10.1109/tbme.2007.905385). IEEE Transactions on Biomedical Engineering, 2008, 55(3): 1043–1055.

[6] Farina D, Jiang N, Rehbaum H, et al. [The extraction of neural information from the surface EMG for the control of upper-limb prostheses: emerging avenues and challenges](https://doi.org/10.1109/tnsre.2014.2305111). IEEE Transactions on Neural Systems and Rehabilitation Engineering, 2014, 22(4): 797–809.

[7] Hahne JM, Bießmann F, Jiang N, et al. [Linear and Nonlinear Regression Techniques for Simultaneous and Proportional Myoelectric Control](https://doi.org/10.1109/TNSRE.2014.2305520). IEEE Transactions on Neural Systems and Rehabilitation Engineering, 2014, 22(2): 269–279.

[8] Jiang N, Vest-Nielsen JL, Muceli S, et al. [EMG-based simultaneous and proportional estimation of wrist/hand kinematics in uni-lateral trans-radial amputees](https://doi.org/10.1186/1743-0003-9-42). Journal of NeuroEngineering and Rehabilitation, 2012, 9: 42.

[9] Au ATC, Kirsch RF. [EMG-based prediction of shoulder and elbow kinematics in able-bodied and spinal cord injured individuals](https://doi.org/10.1109/86.895950). IEEE Transactions on Rehabilitation Engineering, 2000, 8(4): 471–480.

[10] Zhang Q, Liu R, Chen W, et al. [Simultaneous and Continuous Estimation of Shoulder and Elbow Kinematics from Surface EMG Signals](https://doi.org/10.3389/fnins.2017.00280). Frontiers in Neuroscience, 2017, 11: 280.

[11] Raj R, Rejith R, Sivanandan KS. [Real Time Identification of Human Forearm Kinematics from Surface EMG Signal Using Artificial Neural Network Models](https://doi.org/10.1016/j.protcy.2016.08.079). Procedia Technology, 2016, 25: 44–51.

[12] Raj R, Sivanandan KS. [Elbow joint angle and elbow movement velocity estimation using NARX-multiple layer perceptron neural network model with surface EMG time domain parameters](https://doi.org/10.3233/bmr-160525). Journal of Back and Musculoskeletal Rehabilitation, 2017, 30(3): 515–525.

[13] Hajian G, Morin E. [Deep Multi-Scale Fusion of Convolutional Neural Networks for EMG-Based Movement Estimation](https://doi.org/10.1109/TNSRE.2022.3153252). IEEE Transactions on Neural Systems and Rehabilitation Engineering, 2022, 30: 486–495.

[14] Meng Z, Kang J. [Continuous joint velocity estimation using CNN-based deep learning for multi-DoF prosthetic wrist for activities of daily living](https://doi.org/10.3389/fnbot.2023.1185052). Frontiers in Neurorobotics, 2023, 17: 1185052.

[15] Becman EC, Driemeier L, Levin O, et al. [A comparison study of myoelectric regression performances when estimating different types of joint kinematic data](https://doi.org/10.1016/j.eswa.2024.124345). Expert Systems with Applications, 2024, 254: 124345.

[16] Weeks DL, Sherwood DE, Wallace SA. [EMG area scaling and velocity modulations in a spatiotemporally constrained movement](https://doi.org/10.1016/1050-6411(91)90012-T). Journal of Electromyography and Kinesiology, 1991, 1(4): 250–262.

[17] Corcos DM, Gottlieb GL, Agarwal GC. [Organizing principles for single-joint movements. II. A speed-sensitive strategy](https://doi.org/10.1152/jn.1989.62.2.358). Journal of Neurophysiology, 1989, 62(2): 358–368.

[18] Brown JMM, Gilleard W. [Transition from slow to ballistic movement: development of triphasic electromyogram patterns](https://doi.org/10.1007/bf00364466). European Journal of Applied Physiology and Occupational Physiology, 1991, 63(5): 381–386.

[19] Romero Avila E, Disselhorst-Klug C. [Alterations in muscular control when performing unfamiliar elbow flexion and extension movements](https://doi.org/10.1007/s00421-025-05791-5). European Journal of Applied Physiology, 2025, 125(10): 2765–2779.

[20] Tang Z, Zhang K, Sun S, et al. [An upper-limb power-assist exoskeleton using proportional myoelectric control](https://doi.org/10.3390/s140406677). Sensors, 2014, 14(4): 6677–6694.

[21] Tang Z, Yu H, Yang H, et al. [Effect of velocity and acceleration in joint angle estimation for an EMG-Based upper-limb exoskeleton control](https://doi.org/10.1016/j.compbiomed.2021.105156). Computers in Biology and Medicine, 2022, 141: 105156.

[22] Tully TN, Nelson AE, George JA. [Training Movement Velocity Significantly Affects the Performance of Myoelectric Control](https://doi.org/10.1109/TNSRE.2025.3610352). IEEE Transactions on Neural Systems and Rehabilitation Engineering, 2025, 33: 3784–3792.

[23] Becman EC, Driemeier L, Levin O, et al. [Asymmetric Effects of Different Training-Testing Mismatch Types on Myoelectric Regression via Deep Learning](https://doi.org/10.1109/jbhi.2023.3238966). IEEE Journal of Biomedical and Health Informatics, 2023, 27(4): 1857–1868.

[24] Rezaie Zangene A, Samuel OW, Abbasi A, et al. [An efficient attention-driven deep neural network approach for continuous estimation of knee joint kinematics via sEMG signals during running](https://doi.org/10.1016/j.bspc.2023.105103). Biomedical Signal Processing and Control, 2023, 86: 105103.

[25] Liang J, Shi Z, Zhu F, et al. [Gaussian Process Autoregression for Joint Angle Prediction Based on sEMG Signals](https://doi.org/10.3389/fpubh.2021.685596). Frontiers in Public Health, 2021, 9: 685596.

[26] Liu X, Wang J, Liang T, et al. [SE-TCN network for continuous estimation of upper limb joint angles](https://doi.org/10.3934/mbe.2023152). Mathematical Biosciences and Engineering, 2023, 20(2): 3237–3260.

[27] Lin C, Zhao C, Li N, et al. [A linear-attention based network for estimating continuous upper limb movement from surface electromyography](https://doi.org/10.1038/s41598-025-30665-3). Scientific Reports, 2026, 16: 1100.

[28] Han Y, Tao Q, Zhang X. [Multijoint Continuous Motion Estimation for Human Lower Limb Based on Surface Electromyography](https://doi.org/10.3390/s25030719). Sensors, 2025, 25(3): 719.

[29] Abdelhady M, Damiano DL, Bulea TC. [Knee Angle Estimation from Surface EMG during Walking Using Attention-Based Deep Recurrent Neural Networks: Feasibility and Initial Demonstration in Cerebral Palsy](https://doi.org/10.3390/s24134217). Sensors, 2024, 24(13): 4217.

[30] Saad Saoud L, Ibrahim H, Aljarah A, et al. [Improving knee joint angle prediction through Dynamic Contextual Focus and Gated Linear Units](https://doi.org/10.1016/j.compbiomed.2025.111119). Computers in Biology and Medicine, 2025, 197: 111119.

[31] Fritsche O, Camacho S, Hossain MSB, et al. [ULTRA-MoCap: A Multimodal IMU and sEMG Dataset for Upper Body Joint Kinematics Analysis](https://doi.org/10.1038/s41597-026-06687-5). Scientific Data, 2026, 13: 622.

[32] Seth A, Hicks JL, Uchida TK, et al. [OpenSim: Simulating musculoskeletal dynamics and neuromuscular control to study human and animal movement](https://doi.org/10.1371/journal.pcbi.1006223). PLoS Computational Biology, 2018, 14(7): e1006223.

[33] Savitzky A, Golay MJE. [Smoothing and Differentiation of Data by Simplified Least Squares Procedures](https://doi.org/10.1021/ac60214a047). Analytical Chemistry, 1964, 36(8): 1627–1639.

[34] De Luca CJ, Gilmore LD, Kuznetsov M, et al. [Filtering the surface EMG signal: Movement artifact and baseline noise contamination](https://doi.org/10.1016/j.jbiomech.2010.01.027). Journal of Biomechanics, 2010, 43(8): 1573–1579.

[35] Vaswani A, Shazeer N, Parmar N, et al. [Attention Is All You Need](https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html). Advances in Neural Information Processing Systems, 2017, 30.

[36] Yu W, Luo M, Zhou P, et al. [MetaFormer Is Actually What You Need for Vision](https://doi.org/10.1109/CVPR52688.2022.01055). Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2022, 10809–10819.

[37] Shazeer N. [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). arXiv, 2020, 2002.05202.

[38] Bahdanau D, Cho K, Bengio Y. [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473). International Conference on Learning Representations, 2015.

[39] Lu Y, Wang H, Zhou B, et al. [Continuous and simultaneous estimation of lower limb multi-joint angles from sEMG signals based on stacked convolutional and LSTM models](https://doi.org/10.1016/j.eswa.2022.117340). Expert Systems with Applications, 2022, 203: 117340.

[40] Phinyomark A, Khushaba RN, Scheme E. [Feature Extraction and Selection for Myoelectric Control Based on Wearable EMG Sensors](https://doi.org/10.3390/s18051615). Sensors, 2018, 18(5): 1615.

[41] Wilcoxon F. [Individual Comparisons by Ranking Methods](https://doi.org/10.2307/3001968). Biometrics Bulletin, 1945, 1(6): 80–83.

[42] Holm S. [A Simple Sequentially Rejective Multiple Test Procedure](https://www.jstor.org/stable/4615733). Scandinavian Journal of Statistics, 1979, 6(2): 65–70.

[43] Efron B. [Bootstrap Methods: Another Look at the Jackknife](https://doi.org/10.1214/aos/1176344552). The Annals of Statistics, 1979, 7(1): 1–26.

[44] Tully TN, Thomson CJ, Clark GA, et al. [Validity and Impact of Methods for Collecting Training Data for Myoelectric Prosthetic Control Algorithms](https://doi.org/10.1109/tnsre.2024.3400729). IEEE Transactions on Neural Systems and Rehabilitation Engineering, 2024, 32: 1974–1983.

[45] Paskett MD, Brinton MR, Hansen TC, et al. [Activities of daily living with bionic arm improved by combination training and latching filter in prosthesis control comparison](https://doi.org/10.1186/s12984-021-00839-x). Journal of NeuroEngineering and Rehabilitation, 2021, 18(1): 45.

[46] Wang Z, Xiong C, Zhang Q. [Enhancing the online estimation of finger kinematics from sEMG using LSTM with attention mechanisms](https://doi.org/10.1016/j.bspc.2024.105971). Biomedical Signal Processing and Control, 2024, 92: 105971.

[47] Jiang N, Vujaklija I, Rehbaum H, et al. [Is Accurate Mapping of EMG Signals on Kinematics Needed for Precise Online Myoelectric Control?](https://doi.org/10.1109/TNSRE.2013.2287383). IEEE Transactions on Neural Systems and Rehabilitation Engineering, 2014, 22(3): 549–558.

[48] Smith LH, Hargrove LJ, Lock BA, et al. [Determining the optimal window length for pattern recognition-based myoelectric control: balancing the competing effects of classification error and controller delay](https://doi.org/10.1109/tnsre.2010.2100828). IEEE Transactions on Neural Systems and Rehabilitation Engineering, 2011, 19(2): 186–192.

[49] Hwang HJ, Hahne JM, Müller KR. [Real-time robustness evaluation of regression based myoelectric control against arm position change and donning/doffing](https://doi.org/10.1371/journal.pone.0186318). PLoS ONE, 2017, 12(11): e0186318.

[50] Hahne JM, Schweisfurth MA, Koppe M, et al. [Simultaneous control of multiple functions of bionic hand prostheses: Performance and robustness in end users](https://doi.org/10.1126/scirobotics.aat3630). Science Robotics, 2018, 3(19): eaat3630.

[51] Thomson CJ, Tully TN, Stone ES, et al. [Enhancing neuroprosthesis calibration: the advantage of integrating prior training over exclusive use of new data](https://doi.org/10.1088/1741-2552/ad94a7). Journal of Neural Engineering, 2024, 21(6): 066020.

[52] Sartori M, van de Riet J, Farina D. [Estimation of Phantom Arm Mechanics About Four Degrees of Freedom After Targeted Muscle Reinnervation](https://doi.org/10.1109/TMRB.2019.2895791). IEEE Transactions on Medical Robotics and Bionics, 2019, 1(1): 58–64.

[53] Merad M, de Montalivet E, Legrand M, et al. [Assessment of an Automatic Prosthetic Elbow Control Strategy Using Residual Limb Motion for Transhumeral Amputated Individuals With Socket or Osseointegrated Prostheses](https://doi.org/10.1109/TMRB.2020.2970065). IEEE Transactions on Medical Robotics and Bionics, 2020, 2(1): 38–49.

[54] Alshammary NA, Bennett DA, Goldfarb M. [Synergistic Elbow Control for a Myoelectric Transhumeral Prosthesis](https://doi.org/10.1109/tnsre.2017.2781719). IEEE Transactions on Neural Systems and Rehabilitation Engineering, 2018, 26(2): 468–476.

[55] Metzger AJ, Dromerick AW, Holley RJ, et al. [Characterization of compensatory trunk movements during prosthetic upper limb reaching tasks](https://doi.org/10.1016/j.apmr.2012.03.011). Archives of Physical Medicine and Rehabilitation, 2012, 93(11): 2029–2034.

[56] Mamidanna P, Dideriksen JL, Dosen S. [Estimating speed-accuracy trade-offs to evaluate and understand closed-loop prosthesis interfaces](https://doi.org/10.1088/1741-2552/ac8a78). Journal of Neural Engineering, 2022, 19(5): 056012.

[57] Morrell C, Campbell E, Eddy E, et al. [Context-Informed Incremental Learning Improves Throughput and Reduces Drift in Regression-Based Myoelectric Control](https://doi.org/10.1109/TNSRE.2025.3567245). IEEE Transactions on Neural Systems and Rehabilitation Engineering, 2025, 33: 1841–1852.


# 补充方法

## 周期划分与时间对齐

每个试次的完整周期数分别乘以 0.6、0.2 和 0.2 后向下取整，剩余周期按小数部分从大到小分配。小数部分相同时依次优先分给训练集、验证集和测试集。

肌电帧号 $f$ 从 1 开始，子帧号 $k$ 为 0–19，采样时刻为 $(f-1)/100+k/2000$ 秒。按记录时钟将运动学帧区间映射为左闭右开的肌电区间，窗口均位于各自的数据段内。

**表 S1　各速度档的完整屈伸周期及测试窗口数**

| 试次速度 | 完整周期 | 训练周期 | 验证周期 | 测试周期 | 测试窗口 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 慢速 | 165 | 100 | 35 | 30 | 3,493 |
| 常速 | 262 | 157 | 54 | 51 | 4,118 |
| 快速 | 399 | 239 | 83 | 77 | 4,017 |
| 合计 | 826 | 496 | 172 | 158 | 11,628 |

注　各档均包含 12 名受试者的 12 个试次。慢速测试集中，P08 和 P13 各有 1 个完整周期。

## GTCA-Net 模块配置

**表 S2　GTCA-Net 各模块的设置与可训练参数量**

| 模块 | 主要设置 | 输出维度 | 参数量 |
|---|---|:---:|---:|
| 双路卷积编码 | 每路 1 → 8，核长 9，填充 4。最大池化核长与步长均为 4 | 每路 8 × 100 | 160 |
| 融合卷积与池化 | 沿通道拼接，16 → 48，核长 3，填充 1。平均池化核长与步长均为 5 | 48 × 20 | 2,352 |
| 投影与位置编码 | 转置后逐位置投影 48 → 64，加上可学习的位置编码 | 20 × 64 | 4,416 |
| 时序编码块 1 | 逐通道卷积，核长 5，膨胀率 1。GEGLU 通道变换 | 20 × 64 | 25,536 |
| 时序编码块 2 | 逐通道卷积，核长 5，膨胀率 2。GEGLU 通道变换 | 20 × 64 | 25,536 |
| 全窗加性注意力 | 窗末查询与全窗键均为 16 维，20 个位置偏置 | 64 | 2,100 |
| 角速度回归头 | 层归一化，64 → 32 → 1，输出尺度换算 | 1 | 2,241 |
| 合计 | 完整 GTCA-Net | 1 | 62,341 |

注　省略批量维度。卷积输出按通道 × 时间排列，编码块输出按时间 × 特征排列。卷积步长为 1，LeakyReLU 负半轴斜率为 0.3。位置编码按均值为 0、标准差为 0.02 的正态分布初始化。

## 训练实现

对于三种基线模型、Full、A3 和 A4，P02–P04 和 P06–P13 的训练结果取自原始记录，P05 按相同配置补充训练。补充训练时，CNN-LSTM 和 CNN 的部分实现已有更新。波形模型使用 PyTorch 2.11.0 在 RTX 5060 上训练，MLP 在 CPU 上训练。

A1 和 A2 均采用覆盖 12 名受试者的训练记录。在相同受试者、训练条件和随机种子下，两者各步抽取的训练样本均与 Full 一致。A2 按 Full 的顺序初始化网络后移除两个编码块的门控通道分支，使其余各层的初始参数与 Full 相同。

## RMSE 相对变化率

各速度档的 RMSE 组均值相对变化率和个体相对变化率分别为

$$
\rho_m^{\mathrm{group}}=\left(\frac{\overline{M}_m}{\overline{S}_m}-1\right)\times100\%,\qquad \rho_{im}=\left(\frac{M_{im}}{S_{im}}-1\right)\times100\%.\tag{S1}
$$

其中，$\overline{M}_m$ 和 $\overline{S}_m$ 分别为 12 名受试者在三速混训和同速单训下的平均 RMSE。以 10% 为描述个体差异的工程参考线，统计每档相对变化率低于 10% 的人数及三档均低于 10% 的人数。

## 配对比较与多重比较校正

比较解码精度时，RMSE 和 NRMSE 的配对差取对照模型减 GTCA-Net，$R^2$ 的配对差取 GTCA-Net 减对照模型。RMSE 增量的配对差按式（16）计算。消融实验中，个体相对变化率的配对差取各变体与 Full 按式（S1）计算的相对变化率之差，以百分点表示。Wilcoxon 符号秩检验中剔除零差值，绝对值相同的差值取平均秩。

**表 S3　各项配对检验的 Holm 校正范围**

| 对照模型 | 比较内容 | 检验方向 | 校正范围 |
|:---:|---|:---:|---|
| 三种基线 | RMSE 增量 | 单侧、双侧 | 两种检验分别校正，各含 3 个基线 × 3 档速度，共 9 项 |
| 三种基线 | 同一训练方式下的解码精度 | 单侧 | 按训练方式和测试速度分为 6 族，每族 3 个基线 × 3 项指标，共 9 项 |
| A1–A3 | 同速单训精度 | 双侧 | 按指标分为 3 族，每族 3 个变体 × 3 档速度，共 9 项 |
| A1–A4 | 三速混训精度 | 双侧 | 按指标分为 3 族，每族 4 个变体 × 3 档速度，共 12 项 |
| A1–A4 | RMSE 增量、个体相对变化率 | 双侧 | 两项分别校正，每族 4 个变体 × 3 档速度，共 12 项 |

注　三种基线为 CNN-LSTM、CNN 和 MLP。三项精度指标为 RMSE、NRMSE 和 R²。四组消融共涉及 8 个检验族、87 项比较。A4 与 Full 共用单训模型，因此单训精度比较仅纳入 A1–A3。A4 的 RMSE 增量差与其混训 RMSE 差数值相同，两项比较分别在各自的检验族内校正。

## 置信区间估计

每次重采样从 12 名受试者中有放回地抽取 12 人，保留每名受试者的配对关系，分别计算模型指标均值和配对差均值。将随机种子设为 20261221，取 10,000 次重采样所得均值分布的第 2.5 和第 97.5 百分位数作为逐项 95% 置信区间的下限和上限。所有计算均采用未舍入的数据。

# 补充结果

## 单训转为混训后的个体差异

GTCA-Net 的慢速 RMSE 组均值相对增幅为 8.05%，先计算每名受试者的相对变化率再取均值则为 21.87%。以 10% 为工程参考线，慢速、常速和快速条件下的个体相对变化率低于该值的受试者分别有 6、7 和 6 人，其中 2 人在三档速度下均低于该值（图 S1）。P13 的慢速 RMSE 从 0.432 rad/s 增至 1.210 rad/s，绝对增量为 0.778 rad/s，相对增幅为 180.31%。

![12 名受试者的慢速 RMSE 及三档个体相对变化率](figures/gtca_paper_figS1.png)

**图 S1　GTCA-Net 由单训转为混训后的个体解码误差变化**

A　空心点和实心点分别表示慢速单训和三速混训的慢速 RMSE，同一行的两点对应同一名受试者。B　按式（S1）计算的各档个体相对变化率。每名受试者的 RMSE 均取五次独立训练的均值。P08 和 P13 的慢速测试段各含一个完整屈伸周期。

## 不同训练与测试速度组合下的归一化误差

在四种模型中，快速单训后直接用于慢速测试时的平均 NRMSE 均最高，范围为 1.636–1.837。三速混训后，各模型的慢速平均 NRMSE 降至 0.549–0.757，仍高于各自慢速单训时的 0.466–0.556（图 S2）。

![四种模型的训练速度与测试速度组合对应的平均 NRMSE](figures/gtca_paper_figS2.png)

**图 S2　不同训练与测试速度组合下的平均 NRMSE**

A–D　依次为 GTCA-Net、CNN-LSTM、CNN 和 MLP。行表示训练条件，列表示测试速度。各单元格为 12 名受试者的等权均值，四个面板共用同一色标。方框标出各档的同速单训参照，末行为三速统一模型在相应测试段的结果。

## 消融变体的单训精度及转为混训后的误差变化

同速单训时，A1 的慢速和快速平均 RMSE 分别较 Full 高 0.262 和 0.254 rad/s（Holm 校正后 *p* 分别为 0.00439 和 0.01221）。移除门控通道分支（A2）后，12 名受试者中有 10 人的快速单训 RMSE 升高，平均升高 0.144 rad/s（95% 置信区间为 0.070–0.221 rad/s，校正后 *p* = 0.01221）。仅使用窗末特征（A3）时，三档速度下的 RMSE 和 NRMSE 均高于 Full，R² 均低于 Full（9 项比较经 Holm 校正后均 *p* < 0.01）。

**表 S4　完整 GTCA-Net 与四个消融变体的单训 RMSE 及转为三速混训后的变化**

| 测试速度 | 配置 | 单训 RMSE | RMSE 增量 | 组均值相对变化率 | 与 Full 的增量差 |
|:---:|:---:|---:|---:|---:|---:|
| 慢速 | Full | 0.965 | +0.078 | +8.05% | — |
| 慢速 | A1 | 1.226 | −0.046 | −3.71% | −0.123 |
| 慢速 | A2 | 0.999 | +0.172 | +17.26% | +0.095 |
| 慢速 | A3 | 1.374 | +0.120 | +8.73% | +0.042 |
| 慢速 | A4 | 0.965 | +0.126 | +13.05% | +0.048 |
| 常速 | Full | 1.227 | +0.107 | +8.75% | — |
| 常速 | A1 | 1.415 | +0.001 | +0.04% | −0.107 |
| 常速 | A2 | 1.238 | +0.106 | +8.54% | −0.002 |
| 常速 | A3 | 1.864 | −0.104 | −5.60% | −0.212 |
| 常速 | A4 | 1.227 | +0.150 | +12.20% | +0.042 |
| 快速 | Full | 2.018 | +0.199 | +9.84% | — |
| 快速 | A1 | 2.272 | +0.234 | +10.28% | +0.035 |
| 快速 | A2 | 2.162 | +0.187 | +8.64% | −0.012 |
| 快速 | A3 | 2.817 | +0.085 | +3.02% | −0.114 |
| 快速 | A4 | 2.018 | +0.157 | +7.78% | −0.042 |

注　RMSE、增量和增量差的单位均为 rad/s。增量为混训 RMSE 减去同速单训 RMSE，增量差为各变体的增量减去 Full 的增量。组均值相对变化率按式（S1）计算。各项变化均按未舍入值计算。A4 与 Full 共用单训模型。

慢速条件下，A2 的平均 RMSE 增量最大，为 0.172 rad/s，Full 为 0.078 rad/s。按受试者配对比较，A2 的慢速 RMSE 增量平均比 Full 大 0.095 rad/s，个体相对变化率平均高 12.41 个百分点（Holm 校正后 *p* 分别为 0.08203 和 0.10205）。四个变体与 Full 在三档速度下的 12 项增量差和 12 项个体相对变化率差异经校正后均未达统计学显著性。
