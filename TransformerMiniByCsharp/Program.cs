using TransformerMiniByCsharp;

var text = "Hello, World!";
var tokenizer = new CharTokenizer(text);
var inputIds = tokenizer.Tokenize(text[..^1]);
var targetIds = tokenizer.Tokenize(text[1..]);
var rng = new Random(67);
var model = new MiniModel(tokenizer.VocabSize, dModel: 16, maxSeqLen: 32, numLayers: 1, rng);
var setps = 1000;
var parameters = model.Parameters();
Console.WriteLine($"{parameters.Sum(p => p.Data.Length)}");
double lr = 0.1;
for (var i = 0; i < setps; i++)
{
    foreach(var item in parameters)
    {
        item.ZeroGrad();
    }

    var loss = model.Forward(inputIds).CrossEntropyLoss(targetIds);
    loss.Backward();
    foreach (var param in parameters)
    {
        for (int p = 0; p < param.Data.Length; p++)
        {
            param.Data[p] -= lr * param.Grad[p];
        }
    }


    if (i % 50 == 0) Console.WriteLine($"Step {i}, Loss: {loss.Data[0]:F4}");
}

var generated = tokenizer.Tokenize("He");



for(var i = 0; i < 11; i++)
{
    var logits = model.Forward(generated);
    int lastRow = logits.Rows - 1;
    int bestTokenId = 0;
    double bestScore = logits.GetData(lastRow, 0);
    for (var col = 0; col < logits.Cols; col++)
    {
        var score = logits.GetData(lastRow, col);
        if (score > bestScore) 
        {
            bestScore = score;
            bestTokenId = col;
        } 
    }
    generated.Add(bestTokenId);
}



var input = tokenizer.Detokenize(generated);
Console.WriteLine(input);


