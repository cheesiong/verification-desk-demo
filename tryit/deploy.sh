#!/bin/sh
# Deploys "try your own post" to your AWS account in ap-southeast-1.
# Run from this folder after storing the Anthropic API key (see DEPLOY.md).
# You are asked for the access code and the alarm email; neither is written
# to any file here. Only the code's SHA-256 goes to AWS.
set -e
cd "$(dirname "$0")"
REGION=${AWS_REGION:-ap-southeast-1}
STACK=${STACK:-verification-desk-demo}
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
BUCKET="$STACK-code-$ACCOUNT-$REGION"

printf "Access code for visitors (not shown): "; stty -echo; read CODE; stty echo; echo
printf "Email for the AWS budget alarm: "; read EMAIL
HASH=$(printf %s "$CODE" | shasum -a 256 | cut -d' ' -f1); CODE=
SALT=$(openssl rand -hex 16)

BUILD=$(mktemp -d)
cp handler.py "$BUILD/"; cp -R ../triage "$BUILD/triage"; mkdir "$BUILD/data"; cp ../data/evidence.json "$BUILD/data/"
find "$BUILD" -name __pycache__ -prune -exec rm -rf {} +
(cd "$BUILD" && zip -qr bundle.zip .)
KEY="tryit-$(shasum -a 256 "$BUILD/bundle.zip" | cut -c1-12).zip"

aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null || \
  aws s3api create-bucket --bucket "$BUCKET" --region "$REGION" \
    --create-bucket-configuration LocationConstraint="$REGION" >/dev/null
aws s3 cp "$BUILD/bundle.zip" "s3://$BUCKET/$KEY" --region "$REGION" >/dev/null

aws cloudformation deploy --region "$REGION" --stack-name "$STACK" --template-file template.yaml \
  --capabilities CAPABILITY_IAM --parameter-overrides \
  CodeBucket="$BUCKET" CodeKey="$KEY" AccessCodeSha256="$HASH" VisitorSalt="$SALT" AlertEmail="$EMAIL"
aws cloudformation describe-stacks --region "$REGION" --stack-name "$STACK" \
  --query "Stacks[0].Outputs[?OutputKey=='FunctionUrl'].OutputValue" --output text
rm -rf "$BUILD"
