import json
import boto3
import time
from boto3.dynamodb.conditions import Key

# Bedrock client
bedrock = boto3.client(
    service_name='bedrock-runtime',
    region_name='ap-south-1'
)

# DynamoDB resource
dynamodb = boto3.resource(
    service_name='dynamodb',
    region_name='ap-south-1'
)

# DynamoDB table
table = dynamodb.Table('chat-history')


def lambda_handler(event, context):

    # Get user message and session ID
    user_message = event.get('message', 'Hello!')
    session_id   = event.get('session_id', 'default-session')

    # --------------------------------
    # 1️⃣ Load chat history
    # --------------------------------
    response = table.query(
        KeyConditionExpression=Key('session_id').eq(session_id)
    )

    chat_history = []

    for item in sorted(response['Items'], key=lambda x: x['timestamp']):
        chat_history.append({
            "role": "user",
            "content": [{"text": item['user_message']}]
        })

        chat_history.append({
            "role": "assistant",
            "content": [{"text": item['ai_reply']}]
        })

    # Add latest user message
    chat_history.append({
        "role": "user",
        "content": [{"text": user_message}]
    })

    # --------------------------------
    # 2️⃣ Call Bedrock Nova model
    # --------------------------------
    bedrock_response = bedrock.invoke_model(
        modelId='arn:aws:bedrock:ap-south-1:635442762210:inference-profile/apac.amazon.nova-lite-v1:0',
        body=json.dumps({
            "messages": chat_history,
            "inferenceConfig": {
                "maxTokens": 500
            }
        })
    )

    # --------------------------------
    # 3️⃣ Parse AI response
    # --------------------------------
    response_body = json.loads(bedrock_response['body'].read())

    ai_reply = response_body['output']['message']['content'][0]['text']

    # --------------------------------
    # 4️⃣ Save conversation
    # --------------------------------
    table.put_item(
        Item={
            'session_id':   session_id,
            'timestamp':    str(int(time.time())),
            'user_message': user_message,
            'ai_reply':     ai_reply
        }
    )

    # --------------------------------
    # 5️⃣ Return response
    # --------------------------------
    return {
        'statusCode': 200,
        'body': json.dumps({
            'message': ai_reply,
            'session_id': session_id
        })
    }