import aioboto3
import json
from botocore.config import Config
from typing import List, Dict, Any
import asyncio

# Configure boto3 client with appropriate region
config = Config(
    region_name='us-east-1',  # Change to your preferred region
    retries={
        'max_attempts': 100,
        'mode': 'standard'
    }
)

# Initialize Bedrock client
session = aioboto3.Session()

def transform_message(message: Dict[str, Any]) -> Dict[str, Any]:
    """
    Transform message format from 'content': 'xxx' to 'content': [{'text': 'xxx'}]
    
    Args:
        message (Dict[str, Any]): Message in the format {'role': 'xxx', 'content': 'xxx'}
        
    Returns:
        Dict[str, Any]: Transformed message in Bedrock format
    """
    if isinstance(message['content'], str):
        message['content'] = [{'text': message['content']}]
    return message

sem = asyncio.Semaphore(20)

async def call_bedrock(messages: List[Dict[str, Any]], model_id: str) -> Dict[str, Any]:
    """
    Make an asynchronous API call to AWS Bedrock.
    
    Args:
        messages (List[Dict[str, Any]]): List of messages in the conversation format
        model_id (str): The model ID to use 
        
    Returns:
        Dict[str, Any]: The response from Bedrock
    """
    async with sem:
        # Transform messages to Bedrock format
        transformed_messages = [transform_message(msg) for msg in messages]
        system_prompt = messages[0]['content'][0]['text']
        transformed_messages = transformed_messages[1:]
        
        # Make the API call asynchronously
        async with session.client('bedrock-runtime', config=config) as bedrock_runtime:
            response = await bedrock_runtime.converse(
                modelId=model_id,
                messages=transformed_messages,
                system=[
                    {
                        "text": system_prompt
                    }
                ]
            )

    return response 

# async def test_bedrock():
#     messages = [
#         {"role": "system", "content": "You are a helpful AI assistant."},  # Added system message
#         {"role": "user", "content": "Hello, how are you?"},
#         {"role": "assistant", "content": "I'm good, thank you!"}
#     ]
#     try:
#         response = await call_bedrock(messages, "your model id")
#         print("Response from Bedrock:")
#         print(json.dumps(response, indent=2))
#     except Exception as e:
#         print(f"Error occurred: {str(e)}")

# if __name__ == "__main__":
#     import asyncio
#     asyncio.run(test_bedrock())

