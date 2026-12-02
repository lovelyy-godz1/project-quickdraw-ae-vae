# Project 4 — Defense notes (English + Ukrainian hints)

**Do not memorize imaginary percentages.** Open `results/metrics.csv` and read the actual numbers after running the project.

## Suggested order to present

1. **Introduction and why this dataset**: "I compared a convolutional autoencoder and a variational autoencoder using the Google Quick, Draw! dataset. The data consists of human doodles, which lets us evaluate reconstructions and generated drawings visually."
2. **Full collection vs selected subset**: "Quick, Draw! has over 50 million drawings and 345 categories. I deliberately selected five categories: cat, fish, bicycle, mushroom, and butterfly. For each I selected 2,000 training, 400 validation, and 400 test drawings, with seed 2026. So I used 10,000 for training, 2,000 for validation, and 2,000 for testing — 14,000 in total. The rest are not used. The data has no official split in the numpy bitmap files, so I created a disjoint-index, reproducible split." Show `results/dataset_manifest.json`.
3. **Preprocessing**: "Each original sketch is a 28 by 28 grayscale image. I reshape 784 pixel values into a 28×28×1 tensor and normalize pixel intensities from 0–255 to 0–1. I do not resize the images."
4. **AE**: "The encoder compresses a drawing into a latent vector, and the decoder reconstructs the original drawing. The bottleneck controls how much information can be stored."
5. **VAE**: "Unlike AE, the VAE encoder outputs the mean and log variance of a latent distribution. We sample using the reparameterization trick. The training loss combines reconstruction loss and KL divergence, which encourages a latent distribution near a standard normal prior."
6. **Experiment**: "I trained the AE and VAE with latent dimensions 2 and 16, using the same dataset and splitting procedure. The goal was to observe how the bottleneck dimension affects reconstruction and generation."
7. **Plots**: Show `08_original_vs_reconstructed.png`, `03_test_mse_comparison.png`, `04_latent_scatter_*`, and `05_random_samples_*`. Read your *actual* values from `metrics.csv`.
8. **Conclusion**: "The AE and VAE balance reconstruction fidelity and latent-space structure differently. The VAE is designed to support sampling new latent vectors; the ordinary AE does not impose a prior on its latent space."

## Questions your teacher may ask

**Q: The whole dataset has millions of drawings. Why did you only use 14,000?**

A: "To keep the experiment reproducible and practical on my CPU while using a balanced subset. I sampled equally from five chosen classes and used the exact same data for all four models. I documented both the original class counts and my selected splits. I did not claim to use the entire dataset."

**Q: How do you know you didn't accidentally use test examples for training?**

A: "The random sampler uses `replace=False`, and each category's selected original indices are split into three nonoverlapping groups. The code explicitly asserts that all selected indices are unique. I save the original selected indices for auditing."

**Q: What is a bottleneck?**

A: "It is the narrow latent representation between the encoder and decoder. In my project, I compare two or sixteen latent numbers. A small bottleneck forces stronger compression and may lose details."

**Q: Does VAE reconstruct or generate?**

A: "Both. I can encode a real drawing and reconstruct it, or sample a new latent point from the normal prior and decode it into a new image. These are different tasks."

**Q: Why are generated sketches imperfect or blurry?**

A: "The dataset contains many different human drawing styles, and the image has to pass through a small latent code. The VAE also balances reconstruction loss against KL regularization, so a sample can be smoother or less specific. We should not expect it to produce a verified drawing for every class."

**Q: Why can VAE sample new images more reliably than a conventional AE?**

A: "VAE regularizes its latent distribution toward a known normal prior. The conventional AE doesn't force arbitrary latent points to correspond to typical inputs, so random codes may lead to meaningless images."

**Q: What is KL divergence?**

A: "It measures how different the encoded distribution is from the normal prior. The VAE penalizes this divergence to make its latent space more suitable for sampling."

**Q: What is the reparameterization trick?**

A: "Instead of directly sampling a code without gradients, I write z = mean + standard_deviation times epsilon, where epsilon is random normal noise. Gradients can then update the mean and variance parameters."

**Q: Why do you use MSE?**

A: "MSE is the average squared difference between the original and reconstructed pixel values. I calculate it per pixel on the test set in exactly the same way for all models. Smaller values indicate better pixel-level reconstruction, not necessarily more useful latent representation."

**Q: Why is the VAE training loss not directly comparable to the AE training loss?**

A: "The VAE objective includes an additional KL divergence term. Therefore I compare models on an identical test MSE metric, not their total training objectives."

**Q: Are the category names used during model training?**

A: "No. AE and VAE are trained without class labels. The labels are used only for plots and selecting examples."

**Q: Is this classifier or generator?**

A: "It's a representation-learning and generation project. The encoder-decoder reconstructs drawings; the VAE can sample new drawings. I don't predict category labels or report classification accuracy."

**Q: How do you interpret latent scatter plots?**

A: "Each point represents a test drawing encoded as two numbers. I color the points by the actual category label for visualization, although labels were not used for training. Overlap is possible; the model was not trained to separate classes."

**Q: Why choose these five classes?**

A: "I wanted a diverse set of recognizable shapes: animals (cat, fish, butterfly), a vehicle (bicycle), and a natural object (mushroom). Bicycle contains more geometric details than the other classes, which makes reconstruction errors interesting to compare."

**Q: What is interpolation?**

A: "I encode two test drawings, linearly interpolate between their latent vectors, and decode intermediate points. It shows how the model behaves between seen examples. The middle drawings don't need to be real objects."

**Q: Could we train with every original Quick, Draw! image?**

A: "In principle, yes, with enough storage and training resources, but it would be a different, much larger experiment. For this educational comparison I fixed a smaller, balanced subset, and document the limitation."
