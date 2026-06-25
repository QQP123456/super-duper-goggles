import qiskit
from qiskit import QuantumCircuit
from qiskit.providers.aer import AerSimulator

# 创建一个量子电路：1个量子比特，1个经典比特
qc = QuantumCircuit(1, 1)

# 应用Hadamard门到量子比特0
qc.h(0)

# 测量量子比特0到经典比特0
qc.measure(0, 0)

# 使用Aer模拟器
simulator = AerSimulator()

# 执行电路，shots=1024次
job = simulator.run(qc, shots=1024)
result = job.result()
counts = result.get_counts()

print("量子电路验证结果：")
print("测量计数：", counts)

# 简单检查：计数中应该同时有'0'和'1'（大约各半）
if '0' in counts and '1' in counts:
    print("✅ qiskit库工作正常！")
else:
    print("⚠️  结果可能异常，请检查安装。")