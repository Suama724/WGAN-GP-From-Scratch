import torch
import torch.nn as nn

# A deconvolution layer with fixed stride & padding, 
# which can double both H and W.
# Details will be covered later. 
def get_deconv_WGAN_GP(channel_in: int, channel_out: int):
    return nn.ConvTranspose2d(channel_in,
                              channel_out,                                                          
                              kernel_size=5,
                              stride=2,
                              padding=2,
                              output_padding=1)

# Similarly, a convolution layer with totally opposite functions.
# Padding used kernel_size // 2 to ensure the size halfs.
def get_conv_WGAN_GP(channel_in: int, channel_out: int):
    return nn.Conv2d(channel_in,
                     channel_out,
                     kernel_size=5,
                     stride=2,
                     padding=2)
        

class Generator(nn.Module):
    # dim_in should better be considered as the inner dimension 
    # rather than the input dimension.
    # While dim_out still has the meaning of the output dimension,
    # which is the scale of one single mnist picture.
    def __init__(self, 
                 dim_in: int, 
                 dim_out: int,
                 dim_noise: int):
        super().__init__()
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.dim_noise = dim_noise


        dim_aug = 4 * 4 * 4 * dim_in
        self.linear_1 = nn.Linear(dim_noise, dim_aug)
        self.layer_norm_1 = nn.LayerNorm(dim_aug) 
        self.relu = nn.ReLU()
        # Transposed Convolution, aka Deconvolution, is used for upsampling, 
        # which add details to the sample instead of compressing it.
        # While the scales double when the channel halfs, 
        # there's actually no relationship between each other :
        # The scaling of H & W depends on the stride and padding chosen, 
        # and convolution layer itself can reset the num of channels when it wants to do so.    
        self.deconv_1 = get_deconv_WGAN_GP(4 * dim_in, 2 * dim_in)
        self.layer_norm_2 = nn.LayerNorm((2 * dim_in, 8, 8))

        self.deconv_2 = get_deconv_WGAN_GP(2 * dim_in, dim_in)
        self.layer_norm_3 = nn.LayerNorm((dim_in, 14, 14))
        
        self.deconv_3 = get_deconv_WGAN_GP(dim_in, 1)
        self.sigmoid = nn.Sigmoid()


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: noise (batch, 128)
        # --> (batch, dim_aug) = (batch, 4^3 * dim_in)
        x = self.linear_1(x)
        x = self.layer_norm_1(x)
        x = self.relu(x)
        # --> (batch, 4 * dim_in, 4, 4) = (batch, channel, H, W)
        x = x.view(-1, 4 * self.dim_in, 4, 4)
        # --> (batch, 2 * dim_in, 8, 8) = (batch, channel / 2, 2 * H, 2* W)
        x = self.deconv_1(x)
        x = self.layer_norm_2(x)
        x = self.relu(x)
        # --> (batch, 2 * dim_in, 7, 7)
        x = x[:, :, :7, :7]
        # --> (batch, dim_in, 14, 14)
        x = self.deconv_2(x)
        x = self.layer_norm_3(x)
        x = self.relu(x)
        # --> (batch, 1, 28, 28)
        x = self.deconv_3(x)
        x = self.sigmoid(x)
        # --> (batch, dim_out) = (batch, 28 * 28)
        output = x.view(-1, self.dim_out) 
        return output

class Critic(nn.Module):
    def __init__(self,
                 dim_in: int):
        super().__init__()
        self.dim_in = dim_in
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.conv_1 = get_conv_WGAN_GP(1, dim_in)
        self.conv_2 = get_conv_WGAN_GP(dim_in, 2 * dim_in)
        self.conv_3 = get_conv_WGAN_GP(2 * dim_in, 4 * dim_in)
        self.linear = nn.Linear(4 * 4 * 4 * dim_in, 1)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: sample from dataset or generator (batch, 28 * 28) 
        # --> (batch, 1, 28, 28) = (batch, C, H, W)
        x = x.view(-1, 1, 28, 28)
        # --> (batch, 4 * dim_in, 4, 4)
        x = self.leaky_relu(self.conv_1(x))
        x = self.leaky_relu(self.conv_2(x))
        x = self.leaky_relu(self.conv_3(x))
        # --> (batch, 4 * 4 * 4 * dim_in)
        x = x.view(-1, 4 * 4 * 4 * self.dim_in)
        # --> (batch, 1)
        output = self.linear(x)
        # --> (batch,)
        return output.squeeze(1)