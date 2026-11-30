#!/bin/sh
# Removes everything deploy.sh created, and the stored API key.
set -e
REGION=${AWS_REGION:-ap-southeast-1}
STACK=${STACK:-verification-desk-demo}
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
aws cloudformation delete-stack --region "$REGION" --stack-name "$STACK"
aws cloudformation wait stack-delete-complete --region "$REGION" --stack-name "$STACK"
aws s3 rb "s3://$STACK-code-$ACCOUNT-$REGION" --force --region "$REGION"
aws ssm delete-parameter --region "$REGION" --name /verification-desk-demo/anthropic-api-key || true
echo "Removed. Also revoke the API key in the Anthropic Console."
