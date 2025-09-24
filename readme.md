Why DistilGPT-2 as model was the right choice? :

    1. Lightweight and Accessible
        Only ~300MB model size vs. larger GPT models that can be several GB
        Runs efficiently on CPU without requiring expensive GPU hardware

    2. CPU-Optimized Setup
        Perfect for users who don't have CUDA-enabled GPUs

    3. Good Enough for the Task
        Header description is a relatively simple NLP task that doesn't need massive models
        DistilGPT-2 provides coherent, contextually relevant text generation    


How to run your script?: 
    1. Install dependencies (optional, for ML features):
        pip install transformers torch

    2. Run the script:
        python main_file.py [csv_file] [output_file]


Challenges Faced and Solutions:


    Memory and Compatibility Issues: The biggest challenge was handling system-specific compatibility problems, particularly on Apple Silicon Macs where the transformers library can cause bus errors or memory alignment issues. I resolved this by implementing a dual-mode approach - users can choose between ML-powered descriptions or rule-based generation.
    Model Parameter Conflicts: Initially encountered warnings about conflicting max_length and max_new_tokens parameters in the Hugging Face transformers library. Fixed this by standardizing on max_new_tokens and ensuring all generation parameters are compatible with the chosen model architecture.
