# **How Large Language Models Actually Work**

### **Part 1 of the "Understanding LLMs" Series**

*A Journey Inside the AI Brain*

---

> 📚 **Series Navigation**
> **Part 1: Transformer Architecture** ← *You are here*
> [Part 2: Fine-Tuning LLMs →](02-fine-tuning.md)
> [View Full Series](README.md)

---

## **The Magic is Real, But It's Not Magic**

When you chat with ChatGPT, it feels like talking to something that *understands* you. But here's the beautiful truth: underneath that conversation is an elegant pipeline of steps, each building on the last, like a symphony where every instrument knows exactly when to play.

This isn't a dry technical manual. Think of it as a guided tour through a fascinating machine — one that's changing the world. By the end, you'll understand why "Transformer" isn't just a buzzword, but a genuinely clever piece of engineering.

**What You'll Learn in This Article:**
- How AI models turn your words into numbers
- What embeddings and attention really mean
- The complete architecture of transformer models
- Why these models need billions of parameters
- The full journey from input text to generated response

Let's start where every conversation begins: with your words.

---

## **1. Breaking Down Language: The Art of Tokenization**

### **The Problem: Computers Don't Speak Human**

Imagine trying to teach a robot that only understands numbers to read Shakespeare. That's the challenge AI faces with every sentence you type.

When you write:
```
The quick brown fox jumps
```

The AI doesn't see letters or words. It sees... nothing useful. Yet.

### **The Solution: Tokens — Language's Building Blocks**

Think of tokenization like breaking a LEGO castle into individual bricks. Each word (or word-piece) becomes a numbered token:

```
"The quick brown fox"
    ↓
["The", " quick", " brown", " fox"]
    ↓
[320, 1540, 981, 447]
```

**Real-world analogy:** It's like how music notation turns sounds into symbols on a page. The music still *exists*, but now it's in a form musicians can read and share.

> 💡 **Key Insight:** Tokens are the bridge between human language and machine math.

---

## **2. From Numbers to Meaning: The Embedding Matrix**

### **The Problem: Not All Numbers Are Equal**

Having tokens as numbers is great, but here's the catch: the number 320 doesn't inherently mean anything about "The." We need to give these numbers *semantic meaning*.

### **The Solution: A Giant Dictionary of Meaning**

Enter the **embedding matrix** — imagine a massive library where every token has its own encyclopedia entry, but instead of text, the entry is a *position in meaning-space*.

```
Token ID 320 ("The")  →  [0.12, -0.88, 0.45, 0.67, ...]
Token ID 1540 ("cat")  →  [0.91,  0.23, 0.51, 0.82, ...]
Token ID 1541 ("dog")  →  [0.89,  0.25, 0.49, 0.80, ...]
```

**Real-world analogy:** Think of how GPS coordinates work. "Paris" and "Lyon" might seem like just names, but their coordinates (48.8566° N, 2.3522° E) and (45.7640° N, 4.8357° E) tell you they're both in France, roughly 400km apart.

Similarly, "cat" and "dog" get nearby coordinates in meaning-space because they're both pets, both animals, both furry friends.

```
┌─────────────────────────────────────┐
│      Meaning Space (simplified)     │
│                                     │
│         dog •  • cat                │
│                                     │
│                                     │
│    king •              • queen      │
│                                     │
│                    • pizza          │
│                  • burger           │
│                                     │
└─────────────────────────────────────┘
```

> 💡 **Key Insight:** Words that appear in similar contexts get similar embeddings. The model *learns* these relationships from billions of examples.

---

## **3. Position Matters: Teaching the Model About Order**

### **The Problem: Word Salad**

Quick — which makes sense?

- A) "The cat sat on the mat"
- B) "Mat the on sat cat the"

To you, obviously A. But to our model? Without positional information, both look identical — just six tokens floating in space.

### **The Solution: Position Embeddings**

We add a second set of coordinates that encode *where* each word sits in the sentence:

```
Token:     ["The",  "cat",  "sat",  "on",   "the",  "mat"]
Position:  [  0,      1,      2,      3,      4,      5  ]
                     ↓
Each token gets: Word Meaning + Position Info
```

**Real-world analogy:** Think of a concert. The musical notes (tokens) matter, but so does *when* each note is played (position). Play the same notes in a different order, and Beethoven's 5th becomes noise.

```
┌────────────────────────────────────────┐
│  Position 0    Position 1   Position 2 │
│      ↓             ↓            ↓       │
│    [The]  →    →  [cat]  →  →  [sat]   │
│     +              +             +      │
│  "I'm first"  "I'm second"  "I'm third" │
└────────────────────────────────────────┘
```

> 💡 **Key Insight:** Position + Meaning = Complete Understanding

---

## **4. The Transformer Block: Where Thinking Happens**

### **Welcome to the Brain**

Now we reach the heart of the system: the **Transformer block**. If the model is a factory, this is the assembly line where raw materials become finished products.

Modern AI models like GPT-4 or Llama don't have just one of these blocks — they have **dozens** stacked on top of each other, each refining the understanding a bit more.

Every block does two things, in order:

```
╔════════════════════════════════════╗
║     TRANSFORMER BLOCK              ║
║                                    ║
║  Step 1: ATTENTION                 ║
║  "Look around - what's relevant?"  ║
║           ↓                        ║
║  Step 2: THINKING (MLP)            ║
║  "Process what I learned"          ║
╚════════════════════════════════════╝
```

Let's break down each step with real examples.

---

## **5. Attention: The Context Detective**

### **The Problem: Words Don't Exist in Isolation**

Read this sentence:

> *"The animal didn't cross the street because **it** was too tired."*

What does "it" refer to? The animal! You knew that instantly because you understood the *context*.

Now try this one:

> *"The animal didn't cross the street because **it** was too wide."*

Now "it" means the street! Same word, different meaning, all because of context.

### **The Solution: Let Words Talk to Each Other**

**Attention** is the mechanism that lets each word "look around" and ask: *"Which other words in this sentence help me understand my role?"*

```
┌────────────────────────────────────────────────────────────┐
│ The animal didn't cross the street because IT was too wide │
│                                               ↑             │
│                 What does "it" refer to?      │             │
│                                               │             │
│         ┌─────────────────────────────────────┘             │
│         │  Attention connects to relevant words             │
│         ↓                                                   │
│    the STREET ← ← ← strong connection                      │
│    the animal ← ← ← weak connection                        │
└────────────────────────────────────────────────────────────┘
```

**Real-world analogy:** Imagine you're at a loud party trying to have a conversation. Your brain naturally "attends" to your friend's voice while filtering out background noise. You focus on what matters.

That's exactly what Attention does — it filters the noise and amplifies the signal.

### **How It Works (The Simple Version)**

Each word creates three things:

1. **Query**: "What am I looking for?"
2. **Key**: "What do I offer?"
3. **Value**: "Here's my actual information"

Then every word compares its Query against all other Keys to find matches. High match = pay attention. Low match = ignore.

```
     "it"                           "street"
       │                                │
   QUERY: "what noun                 KEY: "I'm a noun,
   am I referring to?"               could be referenced"
       │                                │
       └────────── MATCH! ──────────────┘
              (High attention score)
```

> 💡 **Key Insight:** Attention creates relationships between words, no matter how far apart they are in the sentence.

---

## **6. The MLP Layer: Deep Thinking**

### **After Gathering Context, Time to Think**

Once each word has gathered context through Attention, it passes through the **MLP** (Multi-Layer Perceptron — fancy name for "neural network that thinks").

**Real-world analogy:** Imagine reading a detective novel. The Attention layer is like gathering all the clues from different chapters. The MLP layer is your brain putting those clues together to solve the mystery.

```
┌──────────────────────────────────────┐
│  ATTENTION: Gathered these clues:    │
│  • "bank" appears near "river"       │
│  • "deposit" mentioned earlier       │
│  • "water" in same sentence          │
├──────────────────────────────────────┤
│  MLP: Processing...                  │
│  → "bank" = riverbank, not financial │
│  → Adjust meaning accordingly        │
└──────────────────────────────────────┘
```

The MLP takes all that context and refines the meaning, learns patterns, and performs reasoning.

> 💡 **Key Insight:**
> - **Attention** = Gathering ingredients
> - **MLP** = Cooking the meal

Together, they form one complete "thinking step."

---

## **7. The Secret Sauce: Residual Connections**

### **The Problem: Deep Networks Forget**

Imagine playing telephone with 50 people. By the end, the original message is completely lost. The same thing happens in deep neural networks — information gets garbled as it passes through many layers.

### **The Solution: Keep a Copy of the Original**

**Residual connections** are brilliantly simple: just add a shortcut.

```
                Input: "cat"
                   │
                   ├──────────────────┐
                   ↓                  │
            [ Attention Layer ]       │  Shortcut!
                   ↓                  │
                   +  ← ← ← ← ← ← ← ←┘
                   │
            Output: "cat" + changes
```

**Real-world analogy:** When editing a photo, you work with layers. The original photo always remains underneath. Each adjustment adds to or modifies the original — you never lose your starting point.

The actual operation is dead simple:
```
Output = Input + LayerChanges
```

> 💡 **Key Insight:** Residuals let each layer *add refinements* instead of reconstructing everything from scratch. This makes training deep networks possible.

---

## **8. Keeping Things Stable: Layer Normalization**

### **The Problem: Numbers Go Wild**

Imagine building a tower of blocks, but each new block is randomly 10x bigger or 100x smaller than the last. Your tower would collapse!

Neural networks face the same issue — numbers can explode to billions or shrink to nearly zero, making learning impossible.

### **The Solution: Normalize Before Each Step**

**Layer Normalization** is like having a quality control checkpoint. Before each layer processes data, we:

1. Measure the average and spread of numbers
2. Adjust them to a consistent scale
3. Let the layer learn from stable inputs

**Real-world analogy:** Think of a sound mixing board. The sound engineer normalizes audio levels from different microphones so they're all in the same range before mixing. Too quiet? Boost it. Too loud? Lower it. This prevents distortion.

Modern models use **pre-norm** (normalize *before* each step):

```
╔════════════════════════════════╗
║  Input: [messy numbers]        ║
║     ↓                          ║
║  Normalize → [clean numbers]   ║
║     ↓                          ║
║  Attention Layer               ║
║     ↓                          ║
║  Add Residual                  ║
║     ↓                          ║
║  Normalize → [clean numbers]   ║
║     ↓                          ║
║  MLP Layer                     ║
║     ↓                          ║
║  Add Residual                  ║
╚════════════════════════════════╝
```

> 💡 **Key Insight:** Normalization keeps the math stable, letting us stack dozens of layers without everything breaking.

---

## **9. Multi-Head Attention: Many Minds Are Better Than One**

### **The Problem: Context is Multidimensional**

Consider this sentence:

> *"The lawyer questioned the witness in the old court."*

The word "court" relates to "lawyer" (professional context) AND "witness" (legal context) AND "old" (physical description). One attention mechanism might miss these nuances.

### **The Solution: Multiple Attention Heads**

Instead of one attention mechanism, we run **multiple in parallel** — each learning different patterns:

- **Head 1** might focus on grammar (subject-verb relationships)
- **Head 2** might focus on semantics (word meanings)
- **Head 3** might focus on long-range dependencies (pronouns to nouns)
- **Head 4** might learn something we don't even understand!

```
┌─────────────────────────────────────────────────────────┐
│                     INPUT SENTENCE                      │
└──────────────────┬──────────────────────────────────────┘
                   │
        ┌──────────┴──────────┐
        ↓          ↓          ↓
    [Head 1]   [Head 2]   [Head 3]  ... [Head 12]
   Grammar    Meaning   Long-range
        ↓          ↓          ↓
        └──────────┬──────────┘
                   │
            [Combine All]
                   ↓
           Rich Understanding
```

**Real-world analogy:** Imagine analyzing a painting. You might look at:
- **Color palette** (one perspective)
- **Brushstroke technique** (another perspective)
- **Composition** (yet another perspective)
- **Historical context** (different angle)

Each perspective reveals something unique. Combined, you get the full picture.

**Technical Note:** Modern models typically use 12-96 heads. GPT-3 has 96 heads, each examining the data differently!

> 💡 **Key Insight:** Multiple heads = richer, more nuanced understanding of language.

---

## **10. The MLP in Detail: Where the Thinking Gets Deep**

### **From Context to Comprehension**

After Attention gathers context, the **MLP** (Feed-Forward Network) processes it. Think of it as the "pondering" stage.

**Real-world analogy:** You're a chef. Attention gathered all your ingredients (tomatoes, basil, garlic). Now the MLP is the cooking process — combining, transforming, creating something greater than the sum of parts.

The structure is elegant:

```
┌──────────────────────────────────┐
│  Input (size: 1000 numbers)      │
│            ↓                     │
│  Expand 4× (size: 4000 numbers)  │  ← More room to think
│            ↓                     │
│  Activation (GELU)               │  ← Non-linear magic
│            ↓                     │
│  Compress (size: 1000 numbers)   │  ← Distill insights
│            ↓                     │
│  Output                          │
└──────────────────────────────────┘
```

Why the expansion? More parameters = more capacity to learn complex patterns.

**Technical detail:** The "4×" factor is a design choice. Some models use different ratios for efficiency.

> 💡 **Key Insight:** The MLP is where the model learns abstract concepts and relationships through non-linear transformations.

---

## **11. Putting It All Together: A Complete Transformer Block**

Now let's see how all these pieces work in harmony:

```
┌────────────────────────────────────────────────────────────┐
│                   TRANSFORMER BLOCK                        │
│                                                            │
│  Input: Token representations                              │
│    │                                                       │
│    ├─────────────────────────┐                            │
│    ↓                         │                            │
│  Normalize                   │  Residual                  │
│    ↓                         │  Shortcut                  │
│  Multi-Head Attention        │                            │
│    ↓                         │                            │
│    + ← ← ← ← ← ← ← ← ← ← ← ←┘                            │
│    │                                                       │
│    ├─────────────────────────┐                            │
│    ↓                         │                            │
│  Normalize                   │  Residual                  │
│    ↓                         │  Shortcut                  │
│  MLP (Feed-Forward)          │                            │
│    ↓                         │                            │
│    + ← ← ← ← ← ← ← ← ← ← ← ←┘                            │
│    │                                                       │
│    ↓                                                       │
│  Output: Refined understanding                            │
└────────────────────────────────────────────────────────────┘
```

**Real-world analogy:** Think of this like editing an essay:

1. **Read and gather context** (Attention) — "What are the surrounding sentences saying?"
2. **Add your insights** (MLP) — "How can I improve this paragraph?"
3. **Keep the original** (Residual) — "Don't lose the core message"
4. **Stay balanced** (Normalization) — "Keep the tone consistent"

Repeat this process 30-100 times (that's how many blocks are stacked in large models), and you get incredibly sophisticated understanding.

> 💡 **Key Insight:** Each block refines understanding incrementally. By stacking many blocks, simple patterns become complex intelligence.

---

## **12. The Speed Trick: KV Cache**

### **The Problem: Wasted Computation**

Imagine you're writing a story one word at a time, and after each new word, you re-read the *entire story from the beginning* to decide the next word. Exhausting, right?

That's exactly what happens without optimization. When generating:

```
"The cat sat on the ___"
```

The model has to recompute attention for "The", "cat", "sat", "on" every single time, even though they haven't changed!

### **The Solution: Remember What You've Seen**

The **KV Cache** (Key-Value Cache) is a simple but powerful trick:

**Remember the Keys and Values from previous tokens** so you don't recalculate them.

```
Generation Step 1:
Input: "The"
Compute: K₁, V₁
Cache: [K₁, V₁]

Generation Step 2:
Input: "cat"
Compute: K₂, V₂ (only for "cat")
Cache: [K₁, V₁, K₂, V₂]  ← Kept previous!

Generation Step 3:
Input: "sat"
Compute: K₃, V₃ (only for "sat")
Cache: [K₁, V₁, K₂, V₂, K₃, V₃]  ← Growing list

... and so on
```

**Real-world analogy:** Imagine taking notes during a lecture. Instead of re-listening to the entire lecture every time the professor says something new, you just add to your notes and reference what's already written.

**Impact:** This makes generation **dramatically faster** — sometimes 10-100× speedup!

> 💡 **Key Insight:** Smart caching turns expensive recomputation into cheap lookup. This is why ChatGPT can respond so quickly.

---

## **13. Seeing It in Action: A Concrete Example**

Let's trace a real sentence through a small model:

**Model specs:**
- Embedding size: 768 numbers per token
- Attention heads: 12 (each sees 64 numbers)
- Sequence length: 128 tokens max

**Input sentence:**
```
"The cat sat on the mat"
```

**Journey:**

```
STEP 1: Tokenization
"The cat sat on the mat" → [320, 1540, 981, 1055, 320, 1289]

STEP 2: Embedding
Each token → 768-dimensional vector
Shape: (6 tokens, 768 numbers)

STEP 3: Add Position
Token 0 ("The") → [embedding] + [position_0]
Token 1 ("cat") → [embedding] + [position_1]
... and so on
Shape: Still (6, 768)

STEP 4: Enter Transformer Block #1
├─ Normalize
├─ Attention (12 heads):
│  ├─ Split into heads: (6 tokens, 12 heads, 64 per head)
│  ├─ Compute who attends to whom
│  ├─ "cat" strongly attends to "The" (determiner-noun)
│  ├─ "sat" strongly attends to "cat" (verb-subject)
│  └─ Combine heads back → (6, 768)
├─ Add residual
├─ Normalize
├─ MLP:
│  ├─ Expand: (6, 768) → (6, 3072)
│  ├─ Activate (GELU)
│  └─ Compress: (6, 3072) → (6, 768)
└─ Add residual

STEP 5-30: Repeat Transformer Block 30 more times
Each time, understanding gets richer and more abstract

FINAL STEP: Prediction
Take the last token's vector (768 numbers)
Project to vocabulary size (50,000 words)
Pick most likely next word: "because", "and", "."
```

**Real-world analogy:** It's like reading comprehension in school:
- First read: Get the basic story
- Second read: Notice details
- Third read: Understand themes
- Fourth read: Analyze symbolism

Each transformer block is another "read" with deeper understanding.

---

## **14. Common Questions Answered**

### **Q: Where is the "memory" stored?**

**A:** There's no single memory bank! Context is distributed across all the token vectors as they flow through layers. Each layer refines the representation, encoding more relationships and context.

Think of it like how your brain doesn't store "memory of your childhood home" in one neuron — it's distributed across millions of connections.

---

### **Q: Why do we need so many parameters (billions!)?**

**A:** Each parameter is like a tiny piece of knowledge. To capture the complexity of human language — idioms, sarcasm, technical jargon, poetry, 100+ languages — you need enormous capacity.

**Analogy:** A stick figure uses a few dozen lines. A photorealistic portrait needs thousands of brushstrokes. Language is even more complex than images.

---

### **Q: Why is attention O(T²) and why does that matter?**

**A:** For each token, we compare it against *every* other token. With T tokens, that's T×T comparisons.

**Analogy:** Imagine a party where everyone needs to shake hands with everyone else. With 10 people, that's 45 handshakes. With 100 people, it's 4,950 handshakes. It grows fast!

This is why long contexts (100K+ tokens) are computationally expensive.

---

### **Q: What's the difference between GPT, Llama, and Claude?**

**A:** They all use transformer blocks! The differences are in:
- **Training data** (what they learned from)
- **Size** (number of parameters/blocks)
- **Architectural tweaks** (different attention variants, normalization techniques)
- **Fine-tuning** (how they're trained to be helpful/safe)

Think of it like different car brands — all have engines, wheels, steering, but differ in details and philosophy.

---

## **15. Quick Reference Checklist**

When you read about any transformer model, check:

- ✅ **How many layers/blocks?** (12 = small, 96 = massive)
- ✅ **Embedding dimension?** (768 = modest, 12,288 = huge)
- ✅ **Number of attention heads?** (Usually 12-96)
- ✅ **Pre-norm or post-norm?** (Modern = pre-norm)
- ✅ **Activation function?** (GELU, SwiGLU, etc.)
- ✅ **Context window?** (How many tokens it can process at once)
- ✅ **Causal (autoregressive) or bidirectional?** (GPT = causal, BERT = bidirectional)

---

## **Wrapping Up: The Big Picture**

Let's zoom out and see the complete pipeline:

```
┌──────────────────────────────────────────────────────────────┐
│                    YOUR PROMPT                               │
│              "Write me a poem about AI"                      │
└───────────────────────┬──────────────────────────────────────┘
                        │
                        ↓
┌──────────────────────────────────────────────────────────────┐
│  1. TOKENIZATION                                             │
│     Break into tokens: ["Write", "me", "a", "poem", ...]    │
└───────────────────────┬──────────────────────────────────────┘
                        ↓
┌──────────────────────────────────────────────────────────────┐
│  2. EMBEDDING                                                │
│     Convert to meaning vectors (768-dimensional)             │
└───────────────────────┬──────────────────────────────────────┘
                        ↓
┌──────────────────────────────────────────────────────────────┐
│  3. ADD POSITIONS                                            │
│     Tell model the order of words                            │
└───────────────────────┬──────────────────────────────────────┘
                        ↓
┌──────────────────────────────────────────────────────────────┐
│  4. TRANSFORMER BLOCKS × 30-100 layers                       │
│     Each block:                                              │
│       • Attention: Gather context                            │
│       • MLP: Process and refine                              │
│       • Residuals: Keep original info                        │
│       • Normalize: Stay stable                               │
└───────────────────────┬──────────────────────────────────────┘
                        ↓
┌──────────────────────────────────────────────────────────────┐
│  5. PREDICTION                                               │
│     Convert final vector to next word probabilities          │
│     Pick: "In" (most likely)                                 │
└───────────────────────┬──────────────────────────────────────┘
                        ↓
┌──────────────────────────────────────────────────────────────┐
│  6. REPEAT (autoregressive generation)                       │
│     "Write me a poem about AI In" → predict "circuits"       │
│     "Write me a poem about AI In circuits" → predict "deep"  │
│     ... until complete poem generated                        │
└──────────────────────────────────────────────────────────────┘
```

---

## **Final Thoughts**

What makes transformers remarkable isn't any single component — it's how elegantly they all work together:

- **Tokenization** translates human language to numbers
- **Embeddings** give those numbers meaning
- **Positions** add sequence awareness
- **Attention** builds relationships
- **MLPs** process and learn
- **Residuals** enable depth
- **Normalization** ensures stability

Stack these pieces dozens of times, train on terabytes of text, and you get something that can write poetry, debug code, explain physics, and chat about philosophy.

It's not magic. It's *engineering*. Beautiful, intricate, clever engineering.

And now you understand how it works.

---

## **Bonus: Tiny Code Example**

If you're curious what a transformer block looks like in code, here's a simplified PyTorch version:

```python
import torch
import torch.nn as nn

class TransformerBlock(nn.Module):
    def __init__(self, d_model=768, n_heads=12, d_ff=3072):
        super().__init__()

        # Normalization layers
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

        # Attention (multi-head)
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            batch_first=True
        )

        # Feed-forward network (MLP)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),      # Expand 4x
            nn.GELU(),                      # Activation
            nn.Linear(d_ff, d_model)       # Compress back
        )

    def forward(self, x, mask=None):
        # Pre-norm attention
        normed = self.ln1(x)
        attn_out, _ = self.attention(normed, normed, normed, attn_mask=mask)
        x = x + attn_out  # Residual

        # Pre-norm feed-forward
        normed = self.ln2(x)
        ffn_out = self.ffn(normed)
        x = x + ffn_out  # Residual

        return x

# Usage
block = TransformerBlock()
tokens = torch.randn(1, 10, 768)  # (batch, sequence, dimension)
output = block(tokens)
print(output.shape)  # torch.Size([1, 10, 768])
```

Clean, elegant, powerful.

---

## **What's Next?**

Now that you understand how LLMs work internally, you're ready to learn how to **customize them for your specific needs**.

In **[Part 2: Fine-Tuning LLMs](02-fine-tuning.md)**, we'll explore:
- How to adapt pre-trained models to your domain
- Full fine-tuning vs efficient methods like LoRA
- Practical code examples you can run
- Real-world case studies

**[Continue to Part 2 →](02-fine-tuning.md)**

---

## **Go Explore**

Now that you understand the fundamentals, you can:

- Read research papers and actually understand the diagrams
- Experiment with open-source models (Llama, GPT-2, etc.)
- Appreciate the engineering behind tools you use daily
- Ask smarter questions about AI capabilities and limitations

The transformer architecture isn't the end of AI research — it's a chapter in an ongoing story. But it's the chapter that changed everything.

**Welcome to the future. You now speak its language.**

---

> 📚 **Series Navigation**
> **Part 1: Transformer Architecture** ← *You are here*
> [Part 2: Fine-Tuning LLMs →](02-fine-tuning.md)
> [View Full Series](README.md)

---

*Questions? Thoughts? Find me online and let's discuss. This technology belongs to all of us — understanding it is the first step to shaping its future.*
