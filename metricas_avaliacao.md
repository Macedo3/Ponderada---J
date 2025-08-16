# Métricas de Avaliação para Modelos de Tradução

## BLEU Score (Bilingual Evaluation Understudy)

### Definição
O BLEU é uma métrica automática para avaliar a qualidade de textos traduzidos por máquina, comparando-os com traduções de referência feitas por humanos.

### Implementação
```python
import tensorflow as tf
from collections import Counter
import math

def compute_bleu(reference, candidate, max_n=4):
    """
    Calcula o BLEU score entre uma tradução candidata e referência
    """
    def get_ngrams(tokens, n):
        return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
    
    def modified_precision(ref_tokens, cand_tokens, n):
        ref_ngrams = Counter(get_ngrams(ref_tokens, n))
        cand_ngrams = Counter(get_ngrams(cand_tokens, n))
        
        if len(cand_ngrams) == 0:
            return 0.0
            
        clipped_counts = sum(min(count, ref_ngrams[ngram]) for ngram, count in cand_ngrams.items())
        return clipped_counts / len(cand_ngrams)
    
    # Calcular precisões modificadas para n-gramas
    precisions = []
    for n in range(1, max_n + 1):
        prec = modified_precision(reference, candidate, n)
        if prec == 0:
            return 0.0
        precisions.append(prec)
    
    # Penalty de brevidade
    ref_len = len(reference)
    cand_len = len(candidate)
    
    if cand_len > ref_len:
        bp = 1.0
    else:
        bp = math.exp(1 - ref_len / cand_len) if cand_len > 0 else 0.0
    
    # BLEU score
    if len(precisions) == max_n:
        log_precisions = [math.log(p) for p in precisions]
        geometric_mean = math.exp(sum(log_precisions) / max_n)
        return bp * geometric_mean
    else:
        return 0.0

# Exemplo de uso
reference = ["the", "cat", "is", "on", "the", "mat"]
candidate = ["the", "cat", "sits", "on", "the", "mat"]
bleu_score = compute_bleu(reference, candidate)
print(f"BLEU Score: {bleu_score:.4f}")
```

## ROUGE (Recall-Oriented Understudy for Gisting Evaluation)

### ROUGE-L (Longest Common Subsequence)
```python
def rouge_l(reference, candidate):
    """
    Calcula ROUGE-L baseado na subsequência comum mais longa
    """
    def lcs_length(seq1, seq2):
        m, n = len(seq1), len(seq2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i-1] == seq2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        return dp[m][n]
    
    lcs_len = lcs_length(reference, candidate)
    ref_len = len(reference)
    cand_len = len(candidate)
    
    if ref_len == 0 or cand_len == 0:
        return 0.0
    
    precision = lcs_len / cand_len if cand_len > 0 else 0.0
    recall = lcs_len / ref_len if ref_len > 0 else 0.0
    
    if precision + recall == 0:
        return 0.0
    
    f_score = 2 * precision * recall / (precision + recall)
    return f_score
```

## METEOR (Metric for Evaluation of Translation with Explicit ORdering)

### Características
- Considera sinônimos e variações morfológicas
- Penaliza fragmentação de traduções
- Correlação superior com julgamentos humanos

```python
def meteor_score(reference, candidate, alpha=0.9, beta=3.0, gamma=0.5):
    """
    Implementação simplificada do METEOR score
    """
    def unigram_precision_recall(ref_tokens, cand_tokens):
        ref_set = set(ref_tokens)
        cand_set = set(cand_tokens)
        
        matches = len(ref_set.intersection(cand_set))
        
        precision = matches / len(cand_set) if len(cand_set) > 0 else 0.0
        recall = matches / len(ref_set) if len(ref_set) > 0 else 0.0
        
        return precision, recall, matches
    
    precision, recall, matches = unigram_precision_recall(reference, candidate)
    
    if precision + recall == 0:
        return 0.0
    
    f_mean = (precision * recall) / (alpha * precision + (1 - alpha) * recall)
    
    # Penalty de fragmentação (simplificada)
    chunks = 1  # Assumindo uma fragmentação mínima para esta implementação
    fragmentation_penalty = gamma * (chunks / matches) ** beta if matches > 0 else 1.0
    
    meteor = f_mean * (1 - fragmentation_penalty)
    return max(0.0, meteor)
```

## BERTScore

### Usando embeddings contextuais para avaliação
```python
# Requer transformers library
def bert_score_simple(reference, candidate, model_name='bert-base-multilingual-cased'):
    """
    Implementação simplificada do BERTScore
    Nota: Esta é uma versão conceitual, use a biblioteca oficial bert-score
    """
    try:
        from transformers import AutoTokenizer, AutoModel
        import torch
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        
        # Tokenizar e obter embeddings
        ref_inputs = tokenizer(reference, return_tensors='pt', padding=True)
        cand_inputs = tokenizer(candidate, return_tensors='pt', padding=True)
        
        with torch.no_grad():
            ref_outputs = model(**ref_inputs)
            cand_outputs = model(**cand_inputs)
        
        # Calcular similaridade coseno entre embeddings
        ref_embeddings = ref_outputs.last_hidden_state.mean(dim=1)
        cand_embeddings = cand_outputs.last_hidden_state.mean(dim=1)
        
        similarity = torch.cosine_similarity(ref_embeddings, cand_embeddings)
        return similarity.item()
        
    except ImportError:
        print("BERTScore requer a biblioteca transformers")
        return 0.0
```

## Métricas Customizadas para o Projeto

### Accuracy Específica para Tradução
```python
def translation_accuracy(y_true, y_pred, ignore_index=0):
    """
    Calcula accuracy ignorando tokens de padding
    """
    mask = tf.not_equal(y_true, ignore_index)
    accuracy = tf.equal(y_true, y_pred)
    accuracy = tf.boolean_mask(accuracy, mask)
    return tf.reduce_mean(tf.cast(accuracy, tf.float32))

def perplexity(y_true, y_pred, ignore_index=0):
    """
    Calcula perplexidade do modelo
    """
    mask = tf.not_equal(y_true, ignore_index)
    
    # Cross entropy loss
    loss = tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
    loss = tf.boolean_mask(loss, mask)
    
    # Perplexidade
    perplexity = tf.exp(tf.reduce_mean(loss))
    return perplexity
```

## Avaliação Humana

### Critérios de Avaliação Manual
1. **Adequação**: A tradução preserva o significado?
2. **Fluência**: A tradução soa natural no idioma de destino?
3. **Fidelidade**: Todos os conceitos importantes foram traduzidos?
4. **Clareza**: A tradução é facilmente compreensível?

### Escala de Avaliação (1-5)
- **5**: Perfeita - Tradução natural e precisa
- **4**: Boa - Pequenos erros que não afetam compreensão
- **3**: Adequada - Compreensível mas com alguns problemas
- **2**: Pobre - Muitos erros, dificulta compreensão
- **1**: Inaceitável - Incompreensível ou significado incorreto

## Resultados Esperados do Modelo Tutorial

### Métricas Típicas (Modelo Pequeno)
- **BLEU-4**: 0.12 - 0.18
- **ROUGE-L**: 0.25 - 0.35
- **METEOR**: 0.20 - 0.30
- **Perplexidade**: 8.0 - 15.0

### Comparação com Modelos Profissionais
- **Google Translate**: BLEU ~0.40-0.50
- **Modelos Transformer Grandes**: BLEU ~0.30-0.45
- **Nosso Modelo Tutorial**: BLEU ~0.12-0.18

### Limitações das Métricas Automáticas
1. **Variações válidas**: Múltiplas traduções corretas possíveis
2. **Contexto cultural**: Métricas não capturam nuances culturais
3. **Criatividade**: Traduções criativas podem ser penalizadas
4. **Ordem das palavras**: Diferentes estruturas sintáticas válidas

## Implementação no Projeto

```python
# Integração das métricas no loop de treinamento
class TranslationMetrics:
    def __init__(self):
        self.bleu_scores = []
        self.rouge_scores = []
        
    def update(self, references, candidates):
        for ref, cand in zip(references, candidates):
            bleu = compute_bleu(ref.split(), cand.split())
            rouge = rouge_l(ref.split(), cand.split())
            
            self.bleu_scores.append(bleu)
            self.rouge_scores.append(rouge)
    
    def result(self):
        return {
            'bleu': np.mean(self.bleu_scores),
            'rouge_l': np.mean(self.rouge_scores)
        }
    
    def reset(self):
        self.bleu_scores.clear()
        self.rouge_scores.clear()

# Uso durante avaliação
metrics = TranslationMetrics()
for batch in validation_dataset:
    predictions = model.predict(batch)
    # Converter predictions para texto
    metrics.update(references, predictions)

final_metrics = metrics.result()
print(f"BLEU: {final_metrics['bleu']:.4f}")
print(f"ROUGE-L: {final_metrics['rouge_l']:.4f}")
```
