基于 [WGAN-GP](https://github.com/igul222/improved_wgan_training)

这是一个用 WGAN-GP 优化策略实现的简单图像生成网络 , 所使用的数据集限定为 MNIST . 

由于其本身距今时间不短了 , 而且这个模型一是没有对单种数字进行单独训练 , 二是使用的参数本身也不多 , 自然能力上限十分有限 , 无论用时还是效果与基础的流匹配模型比起来都欠佳 . 

因此只建议用来看看是如何实现的 . 

另 , 将从现在开始努力锻炼自己的英语能力 , 一些不是长篇大论的注释 , 会努力直接用英文写 , 这样一来 ipynb 文件似乎也不太需要了 . 

再另 , 不要直接将这所有代码考进同一个 ipynb ( 比如用 colab ) 进行训练 , 会出现未知来源的参数复用问题导致数据尺寸无法匹配 . 

---

Rewrite from [WGAN-GP](https://github.com/igul222/improved_wgan_training)

This is a simple generative network based on WGAN-GP, based on MNIST dataset ( which cannot be modified ).

To be honest it has poor performance as the capacity is limited as well as I didn't train it seperately according to different labels, which means its only usage is to see how gp and Wasserstain distance is computed during the training process.

BTW, Do Not simply copy all those codes into one .ipynb and ran it in platform like colab, since there's still an unknown problem leading to reuse of a variable, which consequently let the scale unable to match to each other.