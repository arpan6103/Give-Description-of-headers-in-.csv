import csv
import os
import sys
from typing import List, Dict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Try to import ML libraries (graceful fallback if not available)
try:
    from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
    import torch
    ML_LIBRARIES_AVAILABLE = True
except ImportError:
    ML_LIBRARIES_AVAILABLE = False
    logger.info("ML libraries not available. Will use rule-based descriptions.")


class SimpleHeaderDescriptionGenerator:
    """
    A lightweight rule-based generator that uses pattern matching
    to create descriptions for CSV headers.
    """
    
    def generate_description(self, header: str) -> str:
        """Generate description using rule-based approach."""
        header_lower = header.lower().replace('_', ' ').replace('-', ' ')
        
        # Comprehensive rule-based descriptions
        patterns = {
            'invoice': "a unique invoice or bill identifier",
            'vendor': "the name of a supplier or service provider", 
            'supplier': "the name of a supplier or service provider",
            'customer': "customer information or identifier",
            'amount': "a monetary value or financial amount",
            'price': "the cost or price of an item",
            'payment': "payment-related information or date",
            'date': "a date value or timestamp",
            'time': "a time or timestamp value", 
            'id': "a unique identifier or reference number",
            'name': "a name or descriptive title",
            'email': "an email address",
            'phone': "a phone or contact number",
            'address': "a physical or mailing address",
            'status': "a status indicator or state",
            'type': "a category or classification",
            'category': "a grouping or classification",
            'description': "descriptive text or details",
            'quantity': "a count or numerical amount",
            'total': "a calculated sum or total value",
            'tax': "tax amount or tax-related information",
            'discount': "discount amount or percentage",
            'order': "order information or identifier",
            'product': "product name or information",
            'service': "service description or details",
            'location': "a geographical location or place",
            'code': "a code or abbreviated identifier",
            'number': "a numerical value or reference number",
            'due': "due date or deadline information",
            'transaction': "transaction details or identifier"
        }
        
        # Check for pattern matches
        for pattern, description in patterns.items():
            if pattern in header_lower:
                return description
        
        # Default fallback
        return "a data field containing relevant information"


class HeaderDescriptionGenerator:
    """
    A class to generate descriptions for CSV headers using a local language model.
    """
    
    def __init__(self, model_name: str = "distilgpt2"):
        """
        Initialize the generator with a specified model.
        
        Args:
            model_name (str): Name of the Hugging Face model to use
        """
        self.model_name = model_name
        self.generator = None
        self.model_loaded = False
        self._load_model()
    
    def _load_model(self):
        """Load the language model and create a text generation pipeline."""
        if not ML_LIBRARIES_AVAILABLE:
            logger.info("ML libraries not available, skipping model loading.")
            return
            
        try:
            logger.info(f"Loading model: {self.model_name}")
            
            # Load model and tokenizer separately for better control
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,  # Use float32 for stability
                low_cpu_mem_usage=True,
                device_map="cpu"
            )
            
            # Set pad token if not present
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            # Create a text generation pipeline with explicit parameters
            self.generator = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                device=-1,  # Use CPU
                torch_dtype=torch.float32,
                trust_remote_code=False
            )
            
            self.model_loaded = True
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.warning(f"Failed to load ML model: {e}")
            logger.info("Will use rule-based fallback for descriptions.")
            self.model_loaded = False
    
    def generate_description(self, header: str) -> str:
        """
        Generate a description for a single header.
        
        Args:
            header (str): The CSV header to describe
            
        Returns:
            str: Generated description
        """
        # If ML model is not loaded, use rule-based approach
        if not self.model_loaded:
            return self._get_fallback_description(header)
            
        try:
            # Create a prompt that encourages the model to explain the header
            prompt = f"The CSV column '{header}' likely represents"
            
            # Generate text with fixed parameters to avoid conflicts
            result = self.generator(
                prompt,
                max_new_tokens=15,  # Use max_new_tokens instead of max_length
                num_return_sequences=1,
                temperature=0.3,
                do_sample=True,
                truncation=True,
                return_full_text=True,
                clean_up_tokenization_spaces=True
            )
            
            # Extract the generated text and clean it up
            generated_text = result[0]['generated_text']
            description = generated_text[len(prompt):].strip()
            
            # Clean up the description
            description = self._clean_description(description)
            
            # Fallback if description is empty or too short
            if len(description) < 5:
                description = self._get_fallback_description(header)
            
            return description
            
        except Exception as e:
            logger.warning(f"Error generating ML description for '{header}': {e}")
            return self._get_fallback_description(header)
    
    def _clean_description(self, description: str) -> str:
        """
        Clean and format the generated description.
        
        Args:
            description (str): Raw description from the model
            
        Returns:
            str: Cleaned description
        """
        # Remove extra whitespace and newlines
        description = description.replace('\n', ' ').strip()
        
        # Take only the first sentence or clause
        if '.' in description:
            description = description.split('.')[0]
        elif ',' in description and len(description.split(',')[0]) > 10:
            description = description.split(',')[0]
        
        # Ensure it doesn't start with unwanted characters
        description = description.lstrip('.,;:')
        
        # Limit length
        if len(description) > 100:
            description = description[:97] + "..."
        
        # Ensure it starts with a lowercase letter (since our prompt ends with "represents")
        if description and description[0].isupper():
            description = description[0].lower() + description[1:]
        
        return description.strip()
    
    def _get_fallback_description(self, header: str) -> str:
        """
        Generate a rule-based fallback description for headers.
        
        Args:
            header (str): The CSV header to describe
            
        Returns:
            str: Fallback description based on common patterns
        """
        # Use the same logic as SimpleHeaderDescriptionGenerator
        simple_generator = SimpleHeaderDescriptionGenerator()
        return simple_generator.generate_description(header)


def read_csv_headers(file_path: str) -> List[str]:
    """
    Read headers from a CSV file.
    
    Args:
        file_path (str): Path to the CSV file
        
    Returns:
        List[str]: List of header names
    """
    try:
        with open(file_path, 'r', newline='', encoding='utf-8') as file:
            # Try to detect the dialect
            sample = file.read(1024)
            file.seek(0)
            sniffer = csv.Sniffer()
            delimiter = sniffer.sniff(sample).delimiter
            
            # Read the headers
            reader = csv.reader(file, delimiter=delimiter)
            headers = next(reader)
            
            # Clean headers (remove extra whitespace)
            headers = [header.strip() for header in headers]
            
            logger.info(f"Successfully read {len(headers)} headers from {file_path}")
            return headers
            
    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        raise
    except Exception as e:
        logger.error(f"Error reading CSV file: {e}")
        raise


def write_output(results: Dict[str, str], output_file: str = "output.txt"):
    """
    Write results to console and file.
    
    Args:
        results (Dict[str, str]): Dictionary of header -> description mappings
        output_file (str): Output file name
    """
    # Prepare output text
    output_lines = []
    
    print("\n" + "="*60)
    print("CSV HEADER DESCRIPTIONS")
    print("="*60)
    
    for header, description in results.items():
        line = f"{header} → {description}"
        print(line)
        output_lines.append(line)
    
    print("="*60)
    
    # Write to file
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("CSV Header Descriptions\n")
            f.write("="*50 + "\n\n")
            for line in output_lines:
                f.write(line + "\n")
        
        print(f"\nResults saved to: {output_file}")
        
    except Exception as e:
        logger.error(f"Error writing output file: {e}")


def main():
    """Main function to orchestrate the header description generation."""
    
    # Configuration
    csv_file = "sample_data.csv"  # Default CSV file name
    output_file = "output.txt"
    model_name = "distilgpt2"  # Lightweight GPT-2 model
    
    # Check command line arguments
    if len(sys.argv) > 1:
        csv_file = sys.argv[1]
    
    if len(sys.argv) > 2:
        output_file = sys.argv[2]
    
    print(f"CSV Header Description Generator")
    print(f"Input file: {csv_file}")
    print(f"Output file: {output_file}")
    
    # Show which mode will be used
    if ML_LIBRARIES_AVAILABLE:
        print(f"Model: {model_name} (with rule-based fallback)")
    else:
        print(f"Mode: Rule-based (ML libraries not installed)")
    print("-" * 50)
    
    try:
        # Check if input file exists
        if not os.path.exists(csv_file):
            print(f"\nCreating sample CSV file: {csv_file}")
            # Create a sample CSV file with the example headers
            sample_headers = ["Invoice_ID", "Vendor_Name", "Amount", "Payment_Date"]
            with open(csv_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(sample_headers)
            print("Sample file created with example headers.")
        
        # Read headers from CSV
        headers = read_csv_headers(csv_file)
        print(f"\nFound headers: {', '.join(headers)}")
        
        # Initialize the description generator (always try ML first, fallback automatically)
        print("\nInitializing description generator...")
        generator = HeaderDescriptionGenerator(model_name)
        
        # Generate descriptions
        print("\nGenerating descriptions...")
        results = {}
        
        for i, header in enumerate(headers, 1):
            print(f"Processing {i}/{len(headers)}: {header}")
            description = generator.generate_description(header)
            results[header] = description
        
        # Output results
        write_output(results, output_file)
        
        print("\n✓ Processing complete!")
        
    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"An error occurred: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()