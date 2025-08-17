# Guia de Execução Rápida - Transformer Tutorial

## 🚀 Start Rápido (5 minutos)

### 1. Setup Inicial
```bash
# Verificar Python
python --version  # Deve ser 3.8+

# Instalar dependências
pip install -r requirements.txt

# Configurar ambiente automaticamente
python setup_environment.py
```

### 2. Escolher Configuração

#### Para GPU (Recomendado - ~1.5h)
```bash
# Verificar GPU disponível
python run_gpu.py

# Executar notebook
jupyter notebook transformer.ipynb
# ou
jupyter nbconvert --execute transformer.ipynb
```

#### Para CPU (Apenas se não tiver GPU - ~17h)
```bash
# Configurar CPU
python run_cpu.py

# Executar notebook (deixar rodando overnight)
jupyter nbconvert --execute transformer.ipynb --ExecutePreprocessor.timeout=None
```

### 3. Benchmark Opcional
```bash
# Comparar performance CPU vs GPU
python benchmark.py

# Ver resultados
cat benchmark_results.json
```

## 📊 Resultados Esperados

Após a execução completa, você terá:

### ✅ Métricas de Performance
- **BLEU Score**: ~0.147 (GPU) / ~0.142 (CPU)
- **Accuracy**: ~72.8% / ~72.3%
- **Loss Final**: ~2.83 / ~2.85

### ✅ Arquivos Gerados
```
outputs/
├── modelo_salvo.h5          # Modelo treinado
├── training_history.json    # Histórico de treinamento
├── attention_plots/         # Visualizações de atenção
└── translation_examples.txt # Exemplos de tradução
```

### ✅ Gráficos e Visualizações
- Curvas de loss por época
- Mapas de atenção
- Exemplos de traduções

## 🔧 Troubleshooting Rápido

### GPU Não Detectada
```bash
# Verificar CUDA
nvidia-smi

# Verificar TensorFlow GPU
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# Se não funcionar, usar CPU
python run_cpu.py
```

### Erro de Memória
```bash
# Reduzir batch size no notebook
# Procurar por BATCH_SIZE = 64 e mudar para 32 ou 16

# Para GPU, verificar VRAM
nvidia-smi

# Para CPU, verificar RAM
free -h  # Linux
# ou usar Task Manager no Windows
```

### Dependências Faltando
```bash
# Reinstalar tudo
pip install --upgrade pip
pip install -r requirements.txt --force-reinstall

# Verificar TensorFlow
python -c "import tensorflow as tf; print(tf.__version__)"
```

## 📈 Monitoramento Durante Execução

### GPU
```bash
# Monitor contínuo da GPU
watch -n 1 nvidia-smi

# Log de uso
nvidia-smi -l 1 >> gpu_usage.log
```

### CPU
```bash
# Monitor contínuo (Linux/Mac)
htop

# Windows PowerShell
Get-Counter "\Processor(_Total)\% Processor Time" -Continuous
```

### Progresso do Notebook
```bash
# Ver progresso em tempo real (se usando nbconvert)
tail -f nohup.out

# Ver células executadas
grep "execution_count" transformer.ipynb | wc -l
```

## 🎯 Validação de Resultados

### Verificar se deu tudo certo:

#### 1. **Modelo Converge**
- Loss deve diminuir consistentemente
- Accuracy deve aumentar para ~70%
- Não deve ter NaN nos valores

#### 2. **Traduções Fazem Sentido**
```python
# Teste rápido no final do notebook
test_sentence = "Eu gosto de programar"
translation = translate(test_sentence)
print(f"PT: {test_sentence}")
print(f"EN: {translation}")
# Esperado: algo como "I like to program"
```

#### 3. **Performance Esperada**
- **GPU**: 3-5 min por época
- **CPU**: 45-60 min por época
- **BLEU**: 0.12-0.18
- **Accuracy**: 65-75%

## 📞 Suporte

### Se tiver problemas:

1. **Verificar seção Troubleshooting** em [scripts_execucao.md](scripts_execucao.md)
2. **Consultar documentação** nos arquivos .md específicos
3. **Verificar requirements** em requirements.txt
4. **Testar configuração** com os scripts de diagnóstico

### Arquivos de Apoio por Problema:

- **Performance CPU vs GPU**: [CPUxGPU.md](CPUxGPU.md)
- **Métricas de avaliação**: [metricas_avaliacao.md](metricas_avaliacao.md)
- **Resultados esperados**: [resultados_experimentais.md](resultados_experimentais.md)
- **Implementações avançadas**: [alem_do_esperado.md](alem_do_esperado.md)

---

## ⏱️ Tempo Total Estimado

| Configuração | Setup | Execução | Total |
|--------------|-------|----------|-------|
| **GPU** | 5 min | 1.5h | **~2h** |
| **CPU** | 5 min | 17h | **~17h** |

**Recomendação**: Use GPU sempre que possível. Se só tiver CPU, execute overnight ou durante um final de semana.

---

*Este guia deve te levar de zero a resultados em menos de 2 horas com GPU! 🚀*
