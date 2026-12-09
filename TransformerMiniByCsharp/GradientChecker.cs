namespace TransformerMiniByCsharp
{
    public static class GradientChecker
    {

        public static bool CheckGradient(Func<Tensor> function ,params Tensor[] tensors)
        {
            //参数
            double eps = 1e-5;
            double maxError = 0.0;
            double checkError = 1e-3;
            //重置梯度
            foreach (var tensor in tensors)
            {
                tensor.ZeroGrad();
            }

            //推导梯度
            var loss = function();
            loss.Backward();

            int index = 1;
            foreach (var tensor in tensors)
            {
                for (var i = 0; i < tensor.Data.Length; i++)
                {
                    // Implementation for checking gradients
                    var originalValue = tensor.Data[i];

                    tensor.Data[i] = originalValue + eps;
                    var lossPlus = function().Data[0];

                    tensor.Data[i] = originalValue -  eps;
                    var lossMinus = function().Data[0];

                    tensor.Data[i] = originalValue; // Restore original value

                    var numericalGrad = (lossPlus - lossMinus) / (2 * eps);
                    var error = Math.Abs(tensor.Grad[i] - numericalGrad);

                    Console.WriteLine($"The Tensor in index : {index},Tensor[{tensor.Rows},{tensor.Cols}] Index {i}: Analytical Grad = {tensor.Grad[i]}, Numerical Grad = {numericalGrad}, Error = {error}");

                    if (error > maxError)
                    {
                        maxError = error; 
                    }
                }
                index++;
            }

            if (maxError > checkError)
            {
                Console.WriteLine($"Gradient check failed. Max error: {maxError}");
                return false;
            }
            else
            {
                Console.WriteLine($"Gradient check passed. Max error: {maxError}");
                return true;
            }
        }
    }
}
