 [TOP]
# 前言
迁移学习最开始被应用于计算机视觉（CV）领域，并且在一些任务上有着显著的效果。其影响着整个计算机视觉领域，尤其是工业界，越来越多团队在解决问题的时候会优先考虑到迁移学习的方法。这么好的方法在18年之前还仅限与计算机视觉领域，在自然语言处理（NLP）领域仍然发展缓慢，但是理论研究表明迁移学习方法几乎可以应用于任何地方。在一些AI巨头的推动下，越来越多人投入这个研究从而产生出来了一系列的研究成果例如EMLo，UMLFIT，GPT，BERT等，并取得了一定的成绩，尤其是BERT几乎横扫13项NLP任务。本文下面会围绕BERT一一向大家介绍迁移学习应用于NLP领域的一系列的研究。
# 什么是迁移学习？
迁移学习（Transfer Learning）用一句话概况就是把已经训练好的模型迁移到类似任务中，帮助新模型的训练。下图为传统的神经网络构建流程。针对于不同的任务就要做一次不同的操作，那么对于每个任务我们需要大量的数据集以及昂贵的硬件支持，并且有很大的时间开销成本。

![图一 传统的机器学习流程](https://upload-images.jianshu.io/upload_images/9085642-8193b4d8cafb2ede.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

使用迁移学习就不同，下图为迁移学习的方法应用于机器学习的使用流程。

![图二 迁移学习应用于机器学习](https://upload-images.jianshu.io/upload_images/9085642-93b41aed1f905f3f.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

主要分为两个步骤。

1. 利用一些大型的公开数据集训练出一个“通用”的 model 。这个阶段称为 Pre-training 阶段。这个阶段一般由一些大型的公司、组织甚至一些公开的比赛方提供。它们利用庞大的数据集和丰富的硬件资源以及相应的脑力成本去做这样一件事情。
2. 上一阶段靠一个个体或者小型公司是无法做到，而我们只需要用到它们发布的公开模型正对于我们的任务对模型进行微调（fine tuning）就可以了。这一阶段也称为fine tuning阶段。

使用Transfer Learning的好处就在于我们只需要关注fune tuning阶段，而且所需要的数据集比较小，网络结构改变比较小，所需要的时间开销也就不那么大。

当然迁移学习也不是随便乱用，如果使用不恰当就会产生“负迁移（negative transfer）”。那么我们所需要的Pre-training模型一定需要：
1. 大量的数据训练。
2. 模型有足够的泛化能力。

也正是因为这两点使得迁移学习在NLP领域一直发展缓慢。

当然本文不是专门讲解迁移学习是什么的文章，如果大家有兴趣可以参考一下这篇综述《[ALL YOU NEED IS A GOOD INIT](https://arxiv.org/pdf/1511.06422.pdf)》。在本人的Github也fork了一些[迁移学习资料](https://github.com/SkullFang/transferlearning)。这些资料来源于@[jindongwang](https://github.com/jindongwang/transferlearning#1introduction-and-tutorials-%E7%AE%80%E4%BB%8B%E4%B8%8E%E6%95%99%E7%A8%8B)。下面会扒一扒迁移学习在NLP领域的发展历程。看一看Google是如何利用BERT”抢了人头“。

# 迁移学习在NLP领域的发展历程
这个过程可以被看作Google成功”摘桃“的过程。
## BERT结构
首先看一下BERT的结构。下图为BERT与GPT，ELMo结构对比图。图来源于《[BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805)》

![图三 BERT、GPT、ELMo结构对比图](https://upload-images.jianshu.io/upload_images/9085642-757da577cc719906.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

大家很快会发现Googel的BERT跟OpenAI的GPT长的差不多啊，而OpenAI GPT与ELMo结构也差不多。正好它们发表的时间先后顺序正好是ELMo最早，GPT次之，BERT也就18年10月份发布。顺便提一下中间Trm模块就是Google 2017年发表的Transformer。没错大佬们之间就是互相抄（微笑emoji）。开个玩笑，其实行业的发展肯定都是站在巨人的肩上的。当然ELMo当然也借助了相应的成果。本文就沿着这条逻辑线来个刨根问底。
## Word Embedding
说到Word Embedding大家多少也听说过。没听说过也不要紧。这里简单说一下，神经网络的计算一定是个数字的计算，但是无论是English、中文、还是日本語都需要转换成数字向量（vector）才能进行计算。也就是每个词需要对应一个数字的向量。
### One-hot
最开始的做法是把词转换成One-hot向量。如下图 所示。

![图四 Word Embedding之one-hot](https://upload-images.jianshu.io/upload_images/9085642-aa708dc8f1fef691.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

图中的N表示的是语料中所有词的个数。这种方法的思路就是：首先把语料中的所有词与向量中的位置对应起来。然后把句子进行分词，找到该词对应的位置，并且在向量上把相应的位置标为数字1。最后把句子中每个词对应的向量然后拼接成矩阵，这个矩阵再参与后续的运算。这个方法达到的效果为：
1. 成功的把文字转换成了数字向量。
2. 并且保证了文字——向量的唯一性，也就是不同的词向量一定不同。

这就称为一个有效的Word Embedding方法。然后这个方法怎么看都会觉得有点“图样图森破”。没错它遗漏了两个问题。
1. 语料越大N越大，最后的矩阵就越大，在神经网络计算容易导致梯度爆炸。
2. 词向量中没有包含上下文信息。

第一个问题可以用其他的方法去解决。但是第二个问题就是一个本质上的缺陷。如果一个词语中包含了上下文信息，那么将更加体现出自然语言的本质。

### Word2Vec
上文已经提到了One-hot的缺陷问题。那么本小结就需要解决这两个问题才行。首先看一下Word2Vec方法的实现。在Word2Vec中主要有两种训练模式（CBOW和Skip-gram）如下图所示。

![图五 CBOW和Skip-gram两种实现方式](https://upload-images.jianshu.io/upload_images/9085642-030e8dc73d2d0d55.jpg?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

CBOW的思路就是把句子中的某个单词扣掉，拿句子中这个单词的左侧（上文）和这个单词的右侧（下文）作为输入（input），而这个单词作为目标输出（target）。从而训练出这个神经网络模型。而Skip-gram正好相反，它是使用单词作为输入，上下文作为目标输出进行训练。这里举个简单的例子或许会更清晰一点，例如句子 **You are good men!** 这里把**good**作为w(t)，那么w(t-1)就是**are**，w(t-2)就是**You**，w(t+1)就是**men**。那么两种训练方式如下图所示。

![图六 CBOW和Skip-gram训练例子](https://upload-images.jianshu.io/upload_images/9085642-1c321c5e06f4a62d.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

这两种训练方式使用不同的策略训练好这个模型（具体策略不是本文的着重点，如果大家感兴趣可以看本文的引用部分）。然而我们主要不是要用这个模型，而是训练好的隐藏层的权重矩阵。最后只需要使用单词的One-hot向量去乘这个权重矩阵就能够得到word embedding。具体过程如下图所示。

![图七 word embedding过程](https://upload-images.jianshu.io/upload_images/9085642-804ad5a962f19fdc.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

不难看出这种方法成功的解决了之前的两个问题，第一是维度过大，第二是没有利用到上下文。而整个过程中最关键的就是找到权重矩阵W，我们只需要整个权重矩阵W使用查表（look up table）的方式就可以得到单词对应的Word Embedding。而这个权重矩阵W则需要大量的语料训练才能包含我们常见的词。这又是一个很大的问题。实际上Google大佬已经帮我们做好了这件事，Google使用了大量的语料去训练这个网络，得到了权重矩阵W，我们使用只需要调用它提供的库就可以。如果你想要了解更多代码细节可以访问 https://code.google.com/archive/p/word2vec/。
现在自然语言处理中很多都会进行word embedding的操作，也就是使用word2vec，这个使用的过程就如同one-hot类似，一般来说效果会好于单一的one-hot方式。使用其他任务训练好的权重矩阵，作为任务的开始阶段从广义上理解有点“迁移学习”的感觉。不过word2vec是有一定缺陷的。
1. word2vec还是把单词压缩到一维向量中，维度太低没有损失了过多的信息。
2. 无法区分多义词，例如“bank”这个词，有“银行”和“岸边”两个截然不同的意思，然而因为权重矩阵是静态的，bank无论在句子中是什么意思，只会对应一个一维向量。
# EMLo
针对Word2Vec所存在的问题，后人设计出了一个EMLo模型。EMLo模型如下图所示。

![图八 ELMo模型结构示意图](https://upload-images.jianshu.io/upload_images/9085642-8e95fcf091fe2a2e.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

这个模型简化一下看就很简单，首先是E1，E2，...，En，这是单词的Word Embedding向量，可以使用Word2Vec实现，在前文已经说到过Word2Vec是不支持多义词编码的。ELMo说没关系，我来处理一下就可以。通过两层的双向Lstm进行特征抽取，正因为是双向的就可以对前文后文信息进行抽取。那么每一个句子中的单词由中间两个LSTM会得到两个Embedding，这两个Embedding包含了更高层的特征。而这两层Embedding可以理解为包含了词的一些空间信息，词间关系等。由这两个Embedding加上输入的Word Embedding会一同参与其他任务的训练，作为模型的输入。示意图如下图所示。

![图九 ELMo的使用过程](https://upload-images.jianshu.io/upload_images/9085642-f6e0484679ba81c4.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

不难看出EMLo其实就是Word Embedding的高级版。使用方式并没有本质的变化。与图像的Fine-tuning差别还是很远。但是也不能完全磨灭这两者的贡献。
## GPT
GPT是“Generative Pre-Training”的简称。这是OpenAI（OpenAI是马斯克等人创立的一个非盈利组织，主要是为了防止AI灭世）的作品，它的灵感来源于ELMo但是又与ELMo有一定区别。主要区别在于。
1. 抛弃LSTM，使用NLP新宠Transformer（by Google）。
2. 应用到其他任务的模式发生改变。

GPT模型的示意图如下图所示。

![图十 GPT结构示意图](https://upload-images.jianshu.io/upload_images/9085642-d7fb32e3088225d1.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

正如图中所示，猛的一看确实跟ELMo类似。但是细节有些变化。
1. 单向网络结构，只用到了上文信息。
2. 特征提取单元由LSTM换成了Transformer。

其实把网络输入做成单向的是一个错误的选择（具体在BERT上会体现出来）。由结果对比说明Transformer的特征提取能力要远好于LSTM。因为RNN的设计缺陷。本人与一部分研究人员保持一致意见，在未来Transformer会逐渐取代RNN。而Transformer的具体细节，本文在讲BERT的时候会详细的说明，在这里只需要知道Transformer在特征提取方面要比LSTM略胜一筹即可。
怎么把GPT应用到其他的任务中呢？这就与ELMo产生了一定区别。在这里GPT的使用已经与图像的迁移学习很类似了。
简单来说，迁移学习就是去掉了输入层，输出层，把隐藏层的结构以及权重参数用于使用。那么在做迁移学习的时候，我们需要做的就是要把输入的尺寸和输出的尺寸改为原模型的样子。这样才能更好的连接隐藏层。也就是说迁移后的模型一定要与原模型类似。GPT不需要我们重新取设计网络，它只需要改变输入、输出的数据流。就可以进行模型的迁移。具体如下图所示。

![图十一 GPT迁移方法](https://upload-images.jianshu.io/upload_images/9085642-2f2ffa9563e03b9b.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

## BERT
再来看BERT就很轻松了。回顾一下BERT模型结构图，如下图 所示。

![图十二 BERT模型示意图](https://upload-images.jianshu.io/upload_images/9085642-534e31b1a8a1dab3.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

细心的朋友会发现BERT结构其实就是把GPT单向网络结构改成了双向！Google认为一个词的含义仅仅用上文信息还是不够的，还是要用到下文。也就改了那么一点点，BERT就成为了封神之做。
它的迁移学习方式也与GPT极其类似，只需要改变输入输出数据流即可。在论文的原文也给出了相应的改变方式。如图十三所示。

![图十三 使用BERT](https://upload-images.jianshu.io/upload_images/9085642-3335e009df8b6990.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

# BERT细节
本文介绍BERT细节主要分为两个部分，第一个部分是BERT的Pre-training策略，另外一部分就是内部结构细节，在内部结构细节中会把其网络结构剖析出来，把每一个模块都介绍一下。
## BERT的Pre-training
BERT的Pre-training也就是Google在训练这个模型的时候使用到的无监督学习策略，换句话说就是怎么利用文本做无监督学习生成一个通用的语言模型。在这一方面Google做的工作一半在借鉴，一半在创新。总体来说也没有脱离通过**上下文**训练语言模型。策略主要分为两部分。
1. **单词级别** 把语料数据集（Google采用了33亿个单词的文本）随机分为两份A，B。A占比85%，B占比百分之15%。把数据B做类似与CBOW模型的操作，就是根据上下文去猜被遮挡的词（mask）。但是具体细节不同。BERT继续把B拆分成B1(80%)，B2(10%)，B3(10%)进行**Mask**操作，具体操作如下。
**1.1** 用[mask]标记把B1中句子的单词随机遮挡。例如 原语句为**“This is a good job！”**经过改变后**“This is a good [mask]！”**。
**1.2** 把B2句子中的单词随机替换掉。例如 原语句为**“This is a good job！”**经过改变后**“This is a good terrorist！”**。也就是选中的词不会被[mask]这个标记遮挡，而是随机换了一个词。
**1.3** 把B3中语料数据不变。被选中的词既不会被[mask]遮挡，也不会被替换成其他的词而是保持不变。
如下图所示。

![图十四 单词遮挡细节](https://upload-images.jianshu.io/upload_images/9085642-46a7c5a3a3e6b497.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

2. **句子级别** 把语料中的句子随机划分。然后进行两两预测，预测句子二是否为句子一的下文。

## Transformer模型结构总览

BERT模型主要使用了Transformer，这也是Google的工作。BERT的输入和输出与ELMo、GPT类似。所以这一部分主要介绍Transformer的结构。Transformer结构比较复杂，设计灵感来源于Google翻译之前使用的[Seq2Seq](https://papers.nips.cc/paper/5346-sequence-to-sequence-learning-with-neural-networks.pdf)模型。Seq2Seq模型起初是用于机器翻译。还是使用了RNN的结构。

简单来说这个模型分为Encoder和Decoder部分。原文通过Encoder经过的处理后传入Decoder最后与目标结果进行对比。如下图所示。

![图十五 seq2seq模型思路](https://upload-images.jianshu.io/upload_images/9085642-7fc10edffb5b825e.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

而Transformer起初是为了解决RNN的长程记忆退化问题的。所以没有使用RNN结构。借助翻译任务我们理解一下Transformer。如图下图所示。

![图十六 Transformer结构剖析图](https://upload-images.jianshu.io/upload_images/9085642-9a5b1157681b814b.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)


仔细看这个图，分两部分看，第一部分是Encoders，第二部分是Decoders。用目录的方式展示或许更直观。
**Encoders**

> Encoders
>> Encoder（8个）
>>> Self-Attention（MulitiHead）
>>> Add&Normalize
>>>Feed&Forward

**Decoders**
> Decoders
>> Decoder(8个)
>>> Self-Attention（MulitiHead）
>>> Add&Normalize
>>>Feed&Forward
>>>Encoder-Decoder Attention

经过分解之后我们只用知道**Self-Attention**、**Add&Normalize**、**Feed&Forward**、、**Encoder-Decoder Attention**。其中Feed&Forward是前馈神经网络，是神经网络的基础，相信读者已经知道。而剩余部分本文会一一进行解读。

### Base-Attention
首先看自注意力机制（Self-Attention），看这个单词是个拼接起来的就知道必须得了解什么是Attention。解决了什么是Attention再回头看Attention就会清晰很多。
Attention并不是凭空产生的，必定是解决一些问题的。回想之前的RNN结构是挨个单词经过输入后由前文信息产生记忆完成输出。总觉得有些“反人类”。而LSTM是通过“记忆门”、“遗忘门”进行处理，有那么点道理。但是还是没有脱离RNN的本质。既然说反人类，那么我们做一个像人的不就好了。实际上计算机的发展一直是沿着“仿人类”这个思路去设计。首先看人类是如何进行文章翻译。如下图所示。

![图十七 人类翻译——英文>德语](https://upload-images.jianshu.io/upload_images/9085642-3fba7c820303e2dd.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

**人类翻译句子的时候往往会逐词或者逐短语进行翻译，而不是看完整篇文章或者整个长句子进行翻译。**（这里指的是大部分人）。那么就涉及到一个机制，就是我们怎么知道看到哪些词组就该翻译成哪些词呢？换句话说，看到这个词我脑海中蹦出来哪些词与其对应呢？这就是注意力机制，看到待翻译单词会产生出一个注意力（也就是目标单词的概率）。例如中翻英，看到“母亲”就应该想的“mother”，“mom”，看到“注意”就应该想到“watch out”等等。源句中的单词和目标句的单词之间一定会存在一定的关系，只需要找到相应的关系即可完成翻译。由一个动图更加直观理解。Attention机制。

![图十八 Attention中文对英文翻译](https://upload-images.jianshu.io/upload_images/9085642-e6d1a0f850e02c39.gif?imageMogr2/auto-orient/strip)

图中连线的粗细就代表注意力的大小。其中一个小部分分解如下图所示。

![图十九 注意力细节](https://upload-images.jianshu.io/upload_images/9085642-89bebedd2c8cfb1d.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

其中a是attention score是一个权重值。看一下求St的公式就能一目了然。

![](https://upload-images.jianshu.io/upload_images/9085642-2fe2f2b240143b53.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

St有三部分求得，第一部分是y(t-1)，第二部分是S(t-1)。第三部分是Ct。而Ct是attention score的求和。

![](https://upload-images.jianshu.io/upload_images/9085642-6d5037ded10b4e24.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

具体细节需要参考本文的引用部分。

### Self-Attention
理解了Attention的思路之后看Self-Attention就会稍微简单一点，Self-Attention是自我注意力。在Base-Attention中主要是找源句中的词与目标句中词的注意力权重。而Self-Attention是找本句中的词与其余所有词的一个注意力值。结构图如下图所示。

![图二十 Self-Attention细节](https://upload-images.jianshu.io/upload_images/9085642-daafdd5a37a54557.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

其中Q，K，V都是一个权重矩阵，本网络目标就是求这三个权重矩阵。看一下这个Self-Attention的计算过程。如下图所示。

![图二十一 计算过程](https://upload-images.jianshu.io/upload_images/9085642-f88fbedc625ef050.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

* 第一步 Q矩阵与K矩阵相乘。
* 防止数据的相差过大需要做一下尺度缩放，dk是K的维度。
* Mask（opt.）是一个遮挡操作，实际上这一步在输入的时候完成的。
* SoftMax把数据弄成0~1的概率数值。
* 与V矩阵进行点乘。

为了更加直观的理解这个过程，这里给了一个例子，例子来源与https://jalammar.github.io/illustrated-transformer/。这是一篇非常好的博客，清晰明了不废话。以下例子所有的图都来源于该博客。
例子的句子是**“Thinking Machine”**。如下图所示。让我们看看Self-Attention到底做了什么。

![图二十二 计算准备工作](https://upload-images.jianshu.io/upload_images/9085642-981d7207fc6b5029.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

其中WQ、WK、WV是权重矩阵（初始化）。q1是Q的第一行，q2是Q的第二行。k1是K的第一行，k2是K的第二行。v1是V的第一行。v2是V的第二行。

* **步骤一 计算出初始化后的Q，K，V**
如下图所示。

![图二十三 计算过程-第一步](https://upload-images.jianshu.io/upload_images/9085642-a7fd6f4ef747ba9b.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

K和V是输入X与初始化后的权重矩阵相乘得到的。所以Q，K，V可以理解为随机化的权重矩阵。

* **步骤二 计算socre**
用第一个单词的q向量与句子中所有单词的k向量的转置进行相乘(包括自己本身)。过程如下图所示。

![图二十四 第二步计算出score](https://upload-images.jianshu.io/upload_images/9085642-310c5d13c7c3001b.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)
注意图中的数据都是假的。

* **步骤三 缩放一下**
步骤如下图所示。

![图二十五 Scale操作](https://upload-images.jianshu.io/upload_images/9085642-db0e33beff2be721.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

注意 8是默认值。

* **步骤四 计算结果**
如下图所示。

![图二十六 计算结果](https://upload-images.jianshu.io/upload_images/9085642-8d289ab0b821f6fb.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

其中z就是输出。

写成矩阵形式如下图所示。

![图二十七 矩阵形式](https://upload-images.jianshu.io/upload_images/9085642-417dcb5ceff7f3da.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

### Self-Attention（MulitiHead）
在Transformer中用的是Self-Attention的“多头版”。要知道什么是“多头版”就得知道什么是“头”。所谓得“头”就是一组Q，K，V。多头就是多组Q，K，V。用上述例子继续介绍“多头版”比较合适。看看两个“头”长的什么样。如下图所示。

![图二十八 “双头” Self-Attention](https://upload-images.jianshu.io/upload_images/9085642-93e84be6aa3b538e.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)。

初始化不同组得Q，K，V形成一个“头”。每个“头”所学到得东西会不同。在Transformer中使用了8个“头”（在Google-Research得Github中有12个“头”的模型。）按照上一小节内容。一个“头”产生出一个Z。那么多个“头”就有多个Z。如图二十九所示。

![图二十九 八个头的Self-Attention产生八个Z矩阵](https://upload-images.jianshu.io/upload_images/9085642-7468c4ffa5f87e75.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

多个Z的拼接过程也有相应的方法。在文中使用另外一个权重矩阵W0，把Z拼接起来后去乘以这个权重矩阵W0即可得到最后的结果。正如下图所示。

![图三十 多结果拼接方法](https://upload-images.jianshu.io/upload_images/9085642-4857404d532c7b17.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

看到这里是不是已经很过瘾。下面的内容就是一些借鉴，可以简单过一下。

### Add&Normalize
这是两个操作合在一起。注意结构图中的箭头方向。有点参考深度残差网络（Resnet）的感觉。
#### Add
Resnet是经典中的经典，何恺明（Kaiming,He）之作。主要是为了防止神经网络深度过深导致神经网络的退化问题。具体的细节大家可以参考网络内容（也可以参考我的Blog）。在这里Google借助了残差这一思想。如下图所示。

![图三十一 深度残差核心结构图](https://upload-images.jianshu.io/upload_images/9085642-c4432b525ab48cb0.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

#### Normalize
Normalize是数据的标准化，在神经网络中数据通过一层一层的神经网络，数据之间的分布会发生很大的变化。越来越多的研究表明标准化对神经网络的影响是巨大的。而标准化的策略也有很多种。其大概思路就是**数据通过一个公式进行平移，缩放进行分布调整。**在Transformer中使用的是Batch Normalization。如下图所示。

![图三十二 BN操作](https://upload-images.jianshu.io/upload_images/9085642-02992d53b18bfd5c.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

其中h是数据变换公式。两个参数的计算公式也都给出来了。就是一个数学计算。
###Encoder-Decoder Attention
这是Decoder和Encoder不同的地方，其实并没有什么神奇之处。大家可以想一下如果Encoder和Decoder完全相同那么怎么连接呢？为了连接看起来不那么low。这里搞了一个Encoder-Decoder Attention，它的与Self-Attention思路完全一样，只不过它的Q矩阵和V矩阵来源于Encoder，而不再是初始化得到的。如下图所示。

 ![图三十三 Encoder-Decoder 细节](https://upload-images.jianshu.io/upload_images/9085642-a1c427e261d680f4.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

### Positional Embedding
细心的朋友可以看到在Input输入到Transformer的时候还做了一个Positional Embedding的操作，这是因为纯Attention是没有办法知道句子中单词的输入顺序的。所以需要把单词输入之前的位置信息给神经网络。Google这里只是使用了一个公式就完成了位置编码，还有很多其他的方法。公式如下图所示。

![图三十四 Positional Embedding公式](https://upload-images.jianshu.io/upload_images/9085642-384b7746e37228af.png?imageMogr2/auto-orient/strip%7CimageView2/2/w/1240)

其中E表示的是输入、输出的Embedding。

用一个动态图直观理解一下整个过程。如下图所示。

![](https://upload-images.jianshu.io/upload_images/9085642-eaf48636b83c2d4d.gif?imageMogr2/auto-orient/strip)

# 引用

https://www.zhihu.com/question/44832436 (word2vec是如何得到词向量的？)

https://zhuanlan.zhihu.com/p/33173246 (Normalize详解)

https://blog.csdn.net/itplus/article/details/37969519 (word2vec 中的数学原理详解)

https://jalammar.github.io/illustrated-transformer/ （Detail of Transformer）

https://zhuanlan.zhihu.com/p/47282410 (Transformer和Attention理解)

https://zhuanlan.zhihu.com/p/47282410 (Base-attention)

https://zhuanlan.zhihu.com/p/47063917 (Self-attention)

https://zhuanlan.zhihu.com/p/33173246 (History of NLP transfer learning)

https://arxiv.org/pdf/1810.04805.pdf （Attention）

https://arxiv.org/abs/1706.03762 （Transformer）

https://arxiv.org/abs/1802.05365 （ELMo）

https://s3-us-west-2.amazonaws.com/openai-assets/research-covers/language-unsupervised/language_understanding_paper.pdf （GPT）

