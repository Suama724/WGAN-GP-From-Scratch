import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import matplotlib.pyplot as plt

from model import Generator, Critic

class Trainer():
    def __init__(self, config: dict[str, any]):
        # model parameters
        self.dim_in = config['dim']
        self.dim_out = config['output_dim']
        self.dim_noise = config['noise_dim']
        # algorithm parameters
        self.batch = config['batch_size']
        self.critic_iters = config['critic_iters']
        self.gp_lambda = config['lambda']
        self.total_iters = config['iters']
        # optimizer parameters
        self.lr = config['learning_rate']
        self.beta_1 = config['beta_1']
        self.beta_2 = config['beta_2']

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.generator = Generator(dim_in=self.dim_in, 
                                   dim_out=self.dim_out, 
                                   dim_noise=self.dim_noise)
        self.critic = Critic(dim_in=self.dim_in)

        self.optim_generator = optim.AdamW(self.generator.parameters(), 
                                           lr=self.lr, 
                                           betas=(self.beta_1, self.beta_2))

        self.optim_critic = optim.AdamW(self.critic.parameters(), 
                                        lr=self.lr, 
                                        betas=(self.beta_1, self.beta_2))

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5,), std=(0.5,)),
        ])

        self.mnist_dataset = datasets.MNIST(
            root='./data',
            train=True,
            download=True,
            transform=transform
        )

        self.data_loader = DataLoader(
            dataset=self.mnist_dataset,
            batch_size=self.batch,
            shuffle=True,
            drop_last=True
        )

        self.g_losses = []
        self.c_losses = []
        self.gp_penalties = []
        self.sample_dir = './generated_samples'
        os.makedirs(self.sample_dir, exist_ok=True)
        self.fixed_noise = self._get_gaussian_noise(128).to(self.device)

    def _get_gaussian_noise(self, n_examples: int) -> torch.Tensor:
        return torch.randn([n_examples, self.dim_noise], device=self.device)

    # As the gradient of gradient_penalty has input x instead of the nets' parameters,
    # a separate function is needed to compute this specific gradient.
    def _get_gradient_penalty(self, sample_real: torch.Tensor, sample_generated: torch.Tensor) -> torch.Tensor:
        batch = sample_real.size(0)
        eps = torch.rand((batch, 1)).to(self.device)
        sample_combined = (eps * sample_real + (1 - eps) * sample_generated).requires_grad_(True).to(self.device)
        score = self.critic(sample_combined)

        # creating and retaining graph can make it possible to compute the second-order differentiation 
        gradients = torch.autograd.grad(
            outputs=score,
            inputs=sample_combined,
            grad_outputs=torch.ones_like(score).to(self.device),
            create_graph=True,
            retain_graph=True,
        )[0]

        gradients = gradients.view(batch, -1)

        grad_norm = gradients.norm(2, dim=1)
        gradient_penalty = torch.mean((grad_norm - 1)**2)

        return gradient_penalty
    
    # Tool function to view the output.
    def _generate_samples(self, iteration: int):
        self.generator.eval() 
        with torch.no_grad():
            samples = self.generator(self.fixed_noise).cpu()       
        self.generator.train()
        samples = samples.view(-1, 28, 28) 
        samples = (samples + 1) * 0.5 
        fig, axes = plt.subplots(8, 16, figsize=(16, 8))
        for i, ax in enumerate(axes.flat):
            if i < samples.size(0):
                img = samples[i].clamp(0, 1).numpy()
                ax.imshow(img, cmap='gray')
            ax.axis('off')
        plt.subplots_adjust(wspace=0.05, hspace=0.05)
        path = os.path.join(self.sample_dir, f'samples_{iteration:05d}.png')
        fig.savefig(path)
        plt.close(fig)   
        print(f" -> Generated samples saved to {path}")

    # Tool function to track the losses of C & G.
    # In the ideal case the Generator loss curve should have a drop to a rather negetive number at the beginning of the training,
    # Then get a little increase, after which it should keep going down until it reaches its capacity.
    # While the critic curve should have a smaller decrease at the start, then keep flucturating while going through a slight growth. 
    def _plot_losses(self):
        if not self.c_losses or not self.g_losses:
            return
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(self.c_losses, label='Critic Total Loss') 
        ax.plot(self.g_losses, label='Generator Loss', alpha=0.8)       
        ax.set_title("WGAN-GP Training Losses")
        ax.set_xlabel("Iterations")
        ax.set_ylabel("Loss Value")
        ax.legend()
        ax.grid(True)
        loss_path = os.path.join(self.sample_dir, 'training_losses.png')
        fig.savefig(loss_path)
        plt.close(fig)
        print(f" -> Loss plot saved to {loss_path}")



    def run(self):

        self.generator.to(self.device)
        self.critic.to(self.device)

        # As the gradient penalty can't simply get from .backward() , 
        # It's culculation, which take every single batch as input, 
        # should be clearify explicitly.
        # So we need to get the batch by ourself.
        data_iter = iter(self.data_loader)

        print(f"Using Device: {self.device}")

        for main_iter in range(self.total_iters):
            for critic_iter in range(self.critic_iters):
                
                self.optim_critic.zero_grad()

                # To ensure we don't use up all the iterators. 
                try:
                    critic_sample_real = next(data_iter)
                except: 
                    data_iter = iter(self.data_loader)
                    critic_sample_real = next(data_iter)
                # .to() is not an inplace function, 
                # but when we move a nn.Module to the device, there is no need to care about that.
                critic_sample_real = critic_sample_real[0].to(self.device)
                critic_sample_real = critic_sample_real.view(self.batch, -1)
                # The input is not `batch` since the num of the last batch may not be batch_size 
                critic_noise = self._get_gaussian_noise(critic_sample_real.size(0))
                # We don't want to get G's loss since we're training C
                critic_sample_generated = self.generator(critic_noise).detach()
                
                critic_score_real = self.critic(critic_sample_real)
                critic_score_generated = self.critic(critic_sample_generated)

                critic_loss_base = torch.mean(critic_score_generated) - torch.mean(critic_score_real)
                critic_gradient_penalty = self._get_gradient_penalty(critic_sample_real, critic_sample_generated)
                critic_loss_total = critic_loss_base + self.gp_lambda * critic_gradient_penalty

                critic_loss_total.backward()
                self.optim_critic.step()

            self.optim_generator.zero_grad()

            generator_noise = self._get_gaussian_noise(self.batch).to(self.device)
            generator_sample_generated = self.generator(generator_noise)

            generator_score_generated = self.critic(generator_sample_generated)
            generator_loss = -torch.mean(generator_score_generated)

            generator_loss.backward()
            self.optim_generator.step()


            
            self.c_losses.append(critic_loss_total.item())
            self.g_losses.append(generator_loss.item())

            if main_iter % 100 == 0:
                print(f"Iter: {main_iter} | C Loss: {critic_loss_total.item():.4f} | G Loss: {generator_loss.item()}:.4f")


            if main_iter % 500 == 0: 
                self._generate_samples(main_iter)
                self._plot_losses()
            
        self._generate_samples(self.total_iters)
        self._plot_losses()
