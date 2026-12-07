
using TransformerMiniByCsharp;

var tokenizer = new CharTokenizer("Hello, World!");

if(tokenizer.Detokenize(tokenizer.Tokenize("Hello")) == "Hello")
{
    Console.WriteLine("Tokenization and detokenization are consistent.");
}
else
{
    Console.WriteLine("Inconsistency found between tokenization and detokenization.");
}
