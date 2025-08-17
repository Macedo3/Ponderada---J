# Scripts de Automação e Execução

## 🚀 Scripts de Execução

### `run_cpu.py` - Execução Otimizada para CPU
```python
#!/usr/bin/env python3
"""
Script para executar treinamento Transformer otimizado para CPU
"""
import os
import tensorflow as tf
import time
import psutil
from datetime import datetime

def configure_cpu_optimization():
    """Configura TensorFlow para máxima performance em CPU"""
    print("🔧 Configurando otimizações para CPU...")
    
    # Configurar threads para usar todos os cores
    cpu_count = os.cpu_count()
    print(f"📊 Detectados {cpu_count} cores de CPU")
    
    # Configurações de threading
    tf.config.threading.set_intra_op_parallelism_threads(cpu_count)
    tf.config.threading.set_inter_op_parallelism_threads(cpu_count)
    
    # Habilitar otimizações XLA
    tf.config.optimizer.set_jit(True)
    
    # Configurar variáveis de ambiente para máxima performance
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reduzir logs
    os.environ['OMP_NUM_THREADS'] = str(cpu_count)
    os.environ['TF_NUM_INTEROP_THREADS'] = str(cpu_count)
    os.environ['TF_NUM_INTRAOP_THREADS'] = str(cpu_count)
    
    print("✅ Configurações CPU aplicadas")

def monitor_resources():
    """Monitor de recursos do sistema"""
    process = psutil.Process()
    
    def get_stats():
        return {
            'cpu_percent': psutil.cpu_percent(interval=1),
            'memory_gb': process.memory_info().rss / 1024**3,
            'memory_percent': process.memory_percent(),
            'timestamp': datetime.now().strftime('%H:%M:%S')
        }
    
    return get_stats

def main():
    configure_cpu_optimization()
    
    print("🏃‍♂️ Iniciando treinamento em CPU...")
    print("📊 Batch size recomendado para CPU: 32")
    print("⏱️ Tempo estimado: ~17 horas")
    
    # Configurar monitoramento
    monitor = monitor_resources()
    
    # Importar e executar notebook principal
    print("📝 Executando células do notebook...")
    
    # Log inicial de recursos
    stats = monitor()
    print(f"📊 Uso inicial - CPU: {stats['cpu_percent']:.1f}%, RAM: {stats['memory_gb']:.1f}GB")
    
    # Aqui seria importado e executado o código do transformer
    # Por segurança, apenas simulamos a execução
    print("⚠️  Para execução real, use: jupyter nbconvert --execute transformer.ipynb")
    
    return stats

if __name__ == "__main__":
    start_time = time.time()
    stats = main()
    end_time = time.time()
    
    print(f"\n⏱️ Tempo total de configuração: {end_time - start_time:.2f}s")
    print("🎯 Execute o notebook normalmente para treinar o modelo")
```

### `run_gpu.py` - Execução Otimizada para GPU
```python
#!/usr/bin/env python3
"""
Script para executar treinamento Transformer otimizado para GPU
"""
import os
import tensorflow as tf
import time
import subprocess
from datetime import datetime

def check_gpu_availability():
    """Verifica disponibilidade e configuração da GPU"""
    print("🔍 Verificando disponibilidade da GPU...")
    
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if not gpus:
        print("❌ Nenhuma GPU detectada!")
        print("💡 Certifique-se que:")
        print("   - Drivers NVIDIA estão instalados")
        print("   - CUDA está instalado")
        print("   - cuDNN está configurado")
        return False
    
    for i, gpu in enumerate(gpus):
        print(f"✅ GPU {i}: {gpu}")
        
    return True

def configure_gpu_optimization():
    """Configura TensorFlow para máxima performance em GPU"""
    if not check_gpu_availability():
        return False
        
    print("🔧 Configurando otimizações para GPU...")
    
    gpus = tf.config.experimental.list_physical_devices('GPU')
    
    try:
        # Permitir crescimento de memória GPU
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        
        # Configurar política de mixed precision
        policy = tf.keras.mixed_precision.Policy('mixed_float16')
        tf.keras.mixed_precision.set_global_policy(policy)
        print("✅ Mixed precision habilitada (FP16)")
        
        # Habilitar XLA para GPU
        tf.config.optimizer.set_jit(True)
        
        # Configurações adicionais
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
        os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
        
        print("✅ Configurações GPU aplicadas")
        return True
        
    except RuntimeError as e:
        print(f"❌ Erro ao configurar GPU: {e}")
        return False

def get_gpu_info():
    """Obtém informações detalhadas da GPU"""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu', '--format=csv,noheader,nounits'], 
                               capture_output=True, text=True, check=True)
        
        lines = result.stdout.strip().split('\n')
        for i, line in enumerate(lines):
            parts = line.split(', ')
            if len(parts) >= 5:
                name, total_mem, used_mem, util, temp = parts
                print(f"🎮 GPU {i}: {name}")
                print(f"   💾 Memória: {used_mem}MB / {total_mem}MB")
                print(f"   🔥 Utilização: {util}%")
                print(f"   🌡️ Temperatura: {temp}°C")
                
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("⚠️ nvidia-smi não disponível")

def main():
    if not configure_gpu_optimization():
        print("❌ Falha na configuração da GPU")
        return False
    
    print("\n🚀 Iniciando treinamento em GPU...")
    print("📊 Batch size recomendado para GPU: 64")
    print("⏱️ Tempo estimado: ~1.5 horas")
    
    # Mostrar informações da GPU
    get_gpu_info()
    
    print("\n📝 Para executar o notebook:")
    print("   jupyter notebook transformer.ipynb")
    print("   ou")
    print("   jupyter nbconvert --execute transformer.ipynb")
    
    return True

if __name__ == "__main__":
    start_time = time.time()
    success = main()
    end_time = time.time()
    
    print(f"\n⏱️ Tempo de configuração: {end_time - start_time:.2f}s")
    
    if success:
        print("🎯 Sistema pronto para treinamento GPU!")
    else:
        print("❌ Execute run_cpu.py como alternativa")
```

### `setup_environment.py` - Configuração do Ambiente
```python
#!/usr/bin/env python3
"""
Script para configurar ambiente completo do projeto
"""
import subprocess
import sys
import os
import platform
from pathlib import Path

def check_python_version():
    """Verifica versão do Python"""
    version = sys.version_info
    print(f"🐍 Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ necessário")
        return False
    
    print("✅ Versão do Python compatível")
    return True

def install_requirements():
    """Instala dependências do requirements.txt"""
    print("📦 Instalando dependências...")
    
    try:
        # Atualizar pip
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--upgrade', 'pip'])
        
        # Instalar requirements
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
        
        print("✅ Dependências instaladas com sucesso")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Erro na instalação: {e}")
        return False

def setup_jupyter():
    """Configura Jupyter Notebook"""
    print("📓 Configurando Jupyter...")
    
    try:
        # Instalar kernel do IPython
        subprocess.check_call([sys.executable, '-m', 'ipykernel', 'install', '--user', '--name=transformer'])
        
        print("✅ Kernel Jupyter configurado")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Erro no Jupyter: {e}")
        return False

def create_directories():
    """Cria diretórios necessários"""
    dirs = ['outputs', 'models', 'logs', 'visualizations']
    
    for dir_name in dirs:
        Path(dir_name).mkdir(exist_ok=True)
        print(f"📁 Diretório criado: {dir_name}")

def check_gpu_setup():
    """Verifica configuração da GPU"""
    print("\n🎮 Verificando configuração GPU...")
    
    try:
        import tensorflow as tf
        gpus = tf.config.experimental.list_physical_devices('GPU')
        
        if gpus:
            print(f"✅ {len(gpus)} GPU(s) detectada(s)")
            for i, gpu in enumerate(gpus):
                print(f"   GPU {i}: {gpu}")
        else:
            print("⚠️ Nenhuma GPU detectada - apenas CPU disponível")
            
    except ImportError:
        print("⚠️ TensorFlow não instalado ainda")

def print_next_steps():
    """Imprime próximos passos"""
    print("\n🎯 Próximos Passos:")
    print("1. Para CPU: python run_cpu.py")
    print("2. Para GPU: python run_gpu.py") 
    print("3. Abrir Jupyter: jupyter notebook transformer.ipynb")
    print("4. Ou executar direto: jupyter nbconvert --execute transformer.ipynb")
    
    print("\n📁 Estrutura do Projeto:")
    print("├── transformer.ipynb      # Notebook principal")
    print("├── run_cpu.py            # Script CPU")
    print("├── run_gpu.py            # Script GPU")
    print("├── requirements.txt      # Dependências")
    print("├── outputs/              # Resultados")
    print("├── models/               # Modelos salvos")
    print("├── logs/                 # Logs de treinamento")
    print("└── visualizations/       # Gráficos e plots")

def main():
    print("🚀 Configurando Ambiente Transformer")
    print("=" * 50)
    
    # Verificações básicas
    if not check_python_version():
        return False
    
    # Criar diretórios
    create_directories()
    
    # Instalar dependências
    if not install_requirements():
        return False
    
    # Configurar Jupyter
    if not setup_jupyter():
        return False
    
    # Verificar GPU
    check_gpu_setup()
    
    print("\n✅ Ambiente configurado com sucesso!")
    print_next_steps()
    
    return True

if __name__ == "__main__":
    if main():
        print("\n🎉 Setup completo! Pronto para começar.")
    else:
        print("\n❌ Setup falhou. Verifique os erros acima.")
```

### `benchmark.py` - Script de Benchmark CPU vs GPU
```python
#!/usr/bin/env python3
"""
Script para comparar performance CPU vs GPU
"""
import tensorflow as tf
import time
import psutil
import json
from datetime import datetime
import matplotlib.pyplot as plt

class PerformanceBenchmark:
    def __init__(self):
        self.results = {
            'cpu': {},
            'gpu': {},
            'comparison': {}
        }
    
    def setup_cpu(self):
        """Configura ambiente para CPU"""
        # Desabilitar GPU
        tf.config.set_visible_devices([], 'GPU')
        
        # Otimizações CPU
        tf.config.threading.set_intra_op_parallelism_threads(0)
        tf.config.threading.set_inter_op_parallelism_threads(0)
        tf.config.optimizer.set_jit(True)
        
        print("🖥️ Configuração CPU ativada")
    
    def setup_gpu(self):
        """Configura ambiente para GPU"""
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if not gpus:
            print("❌ GPU não disponível")
            return False
            
        # Configurar GPU
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        
        # Mixed precision
        policy = tf.keras.mixed_precision.Policy('mixed_float16')
        tf.keras.mixed_precision.set_global_policy(policy)
        
        print("🎮 Configuração GPU ativada")
        return True
    
    def create_simple_transformer(self, vocab_size=8192, d_model=128):
        """Cria modelo Transformer simplificado para benchmark"""
        inputs = tf.keras.Input(shape=(None,))
        
        # Embedding simples
        x = tf.keras.layers.Embedding(vocab_size, d_model)(inputs)
        
        # Transformer block simplificado
        attention = tf.keras.layers.MultiHeadAttention(
            num_heads=8, key_dim=d_model//8
        )(x, x)
        x = tf.keras.layers.Add()([x, attention])
        x = tf.keras.layers.LayerNormalization()(x)
        
        # FFN
        ffn = tf.keras.layers.Dense(512, activation='relu')(x)
        ffn = tf.keras.layers.Dense(d_model)(ffn)
        x = tf.keras.layers.Add()([x, ffn])
        x = tf.keras.layers.LayerNormalization()(x)
        
        # Output
        outputs = tf.keras.layers.Dense(vocab_size)(x)
        
        model = tf.keras.Model(inputs, outputs)
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def generate_dummy_data(self, batch_size=32, seq_len=50, vocab_size=8192):
        """Gera dados dummy para benchmark"""
        x = tf.random.uniform((batch_size, seq_len), maxval=vocab_size, dtype=tf.int32)
        y = tf.random.uniform((batch_size, seq_len), maxval=vocab_size, dtype=tf.int32)
        return x, y
    
    def benchmark_device(self, device_name, setup_func, batch_size=32):
        """Executa benchmark em um dispositivo específico"""
        print(f"\n🔄 Benchmark {device_name}...")
        
        # Configurar dispositivo
        if device_name == 'GPU' and not setup_func():
            return None
        elif device_name == 'CPU':
            setup_func()
        
        # Criar modelo
        model = self.create_simple_transformer()
        
        # Dados de teste
        x_train, y_train = self.generate_dummy_data(batch_size)
        
        # Compilar modelo
        start_compile = time.time()
        model(x_train[:1])  # Warm-up
        compile_time = time.time() - start_compile
        
        # Benchmark treinamento
        start_train = time.time()
        memory_before = psutil.virtual_memory().used / 1024**3
        
        # Simular 5 passos de treinamento
        for step in range(5):
            with tf.GradientTape() as tape:
                predictions = model(x_train)
                loss = tf.keras.losses.sparse_categorical_crossentropy(
                    y_train, predictions
                )
                loss = tf.reduce_mean(loss)
            
            gradients = tape.gradient(loss, model.trainable_variables)
            optimizer = tf.keras.optimizers.Adam()
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        
        train_time = time.time() - start_train
        memory_after = psutil.virtual_memory().used / 1024**3
        
        # Benchmark inferência
        start_inference = time.time()
        for _ in range(10):
            _ = model(x_train)
        inference_time = time.time() - start_inference
        
        results = {
            'compile_time': compile_time,
            'train_time_5_steps': train_time,
            'inference_time_10_batches': inference_time,
            'memory_usage_gb': memory_after - memory_before,
            'batch_size': batch_size,
            'timestamp': datetime.now().isoformat()
        }
        
        print(f"✅ {device_name} benchmark completo")
        print(f"   Compilação: {compile_time:.2f}s")
        print(f"   Treino (5 steps): {train_time:.2f}s")
        print(f"   Inferência (10 batches): {inference_time:.2f}s")
        print(f"   Memória: {results['memory_usage_gb']:.2f}GB")
        
        return results
    
    def run_comparison(self):
        """Executa comparação completa"""
        print("🏁 Iniciando Benchmark CPU vs GPU")
        print("=" * 50)
        
        # Benchmark CPU
        cpu_results = self.benchmark_device('CPU', self.setup_cpu)
        if cpu_results:
            self.results['cpu'] = cpu_results
        
        # Limpar sessão TensorFlow
        tf.keras.backend.clear_session()
        
        # Benchmark GPU
        gpu_results = self.benchmark_device('GPU', self.setup_gpu)
        if gpu_results:
            self.results['gpu'] = gpu_results
        
        # Calcular comparações
        if cpu_results and gpu_results:
            self.results['comparison'] = {
                'train_speedup': cpu_results['train_time_5_steps'] / gpu_results['train_time_5_steps'],
                'inference_speedup': cpu_results['inference_time_10_batches'] / gpu_results['inference_time_10_batches'],
                'memory_efficiency': cpu_results['memory_usage_gb'] / gpu_results['memory_usage_gb']
            }
        
        self.print_summary()
        self.save_results()
    
    def print_summary(self):
        """Imprime resumo dos resultados"""
        print("\n📊 RESUMO DO BENCHMARK")
        print("=" * 50)
        
        if 'cpu' in self.results and 'gpu' in self.results:
            comp = self.results['comparison']
            print(f"🚀 Speedup Treinamento: {comp['train_speedup']:.1f}x")
            print(f"⚡ Speedup Inferência: {comp['inference_speedup']:.1f}x")
            print(f"💾 Eficiência Memória: {comp['memory_efficiency']:.1f}x")
        
        print("\n📈 Detalhes por Dispositivo:")
        for device, results in self.results.items():
            if device != 'comparison' and results:
                print(f"\n{device.upper()}:")
                for metric, value in results.items():
                    if isinstance(value, float):
                        print(f"  {metric}: {value:.3f}")
                    else:
                        print(f"  {metric}: {value}")
    
    def save_results(self):
        """Salva resultados em arquivo JSON"""
        with open('benchmark_results.json', 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\n💾 Resultados salvos em benchmark_results.json")

def main():
    benchmark = PerformanceBenchmark()
    benchmark.run_comparison()

if __name__ == "__main__":
    main()
```

## 📋 Comandos de Execução

### Configuração Inicial
```bash
# 1. Configurar ambiente
python setup_environment.py

# 2. Verificar instalação
python -c "import tensorflow as tf; print('TF Version:', tf.__version__); print('GPU Available:', tf.config.list_physical_devices('GPU'))"
```

### Execução CPU
```bash
# Configurar e executar em CPU
python run_cpu.py

# Executar notebook diretamente
jupyter nbconvert --execute transformer.ipynb --ExecutePreprocessor.timeout=None
```

### Execução GPU
```bash
# Configurar e executar em GPU
python run_gpu.py

# Com configurações específicas de GPU
CUDA_VISIBLE_DEVICES=0 python run_gpu.py
```

### Benchmark Comparativo
```bash
# Executar benchmark completo
python benchmark.py

# Ver resultados
cat benchmark_results.json
```

### Monitoramento de Recursos
```bash
# Durante execução CPU
htop
iostat -x 1

# Durante execução GPU
nvidia-smi -l 1
watch -n 1 nvidia-smi
```

## 🛠️ Troubleshooting

### Problemas Comuns CPU
```bash
# Verificar cores disponíveis
python -c "import os; print('CPU Cores:', os.cpu_count())"

# Verificar uso de memória
free -h
```

### Problemas Comuns GPU
```bash
# Verificar drivers NVIDIA
nvidia-smi

# Verificar CUDA
nvcc --version

# Verificar TensorFlow GPU
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### Logs de Debug
```bash
# Habilitar logs verbosos TensorFlow
export TF_CPP_MIN_LOG_LEVEL=0

# Logs de GPU
export CUDA_LAUNCH_BLOCKING=1
```
