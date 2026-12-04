#!/usr/bin/env bash
# One-time AWS setup for the cereal price pipeline.
#
#   export CEREAL_BUCKET=jhenley-cereal-forecast-lake    # must be globally unique
#   export AWS_REGION=us-east-1
#   export BUDGET_EMAIL=you@example.com                  # optional: cost alert
#   bash infra/setup_aws.sh
#
# Creates: an encrypted, private S3 bucket (the data lake), a Glue database
# (the catalog), an Athena workgroup with a 1 GB per-query scan cap, and an
# optional $5/month budget alert. Safe to re-run.
set -euo pipefail

: "${CEREAL_BUCKET:?set CEREAL_BUCKET}"
REGION="${AWS_REGION:-us-east-1}"
DB="${CEREAL_GLUE_DATABASE:-cereal_forecast}"
WG="${CEREAL_ATHENA_WORKGROUP:-cereal-forecast}"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
echo "Account $ACCOUNT, region $REGION, bucket $CEREAL_BUCKET"

# --- S3 bucket (private, encrypted, versioned so raw snapshots can't be lost)
if ! aws s3api head-bucket --bucket "$CEREAL_BUCKET" 2>/dev/null; then
  if [ "$REGION" = "us-east-1" ]; then
    aws s3api create-bucket --bucket "$CEREAL_BUCKET" --region "$REGION"
  else
    aws s3api create-bucket --bucket "$CEREAL_BUCKET" --region "$REGION" \
      --create-bucket-configuration LocationConstraint="$REGION"
  fi
fi
aws s3api put-public-access-block --bucket "$CEREAL_BUCKET" --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3api put-bucket-encryption --bucket "$CEREAL_BUCKET" --server-side-encryption-configuration \
  '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}'
aws s3api put-bucket-versioning --bucket "$CEREAL_BUCKET" --versioning-configuration Status=Enabled
# Athena query results are disposable: expire them after 7 days
aws s3api put-bucket-lifecycle-configuration --bucket "$CEREAL_BUCKET" --lifecycle-configuration '{
  "Rules":[{"ID":"expire-athena-results","Status":"Enabled","Filter":{"Prefix":"athena-results/"},
            "Expiration":{"Days":7}}]}'

# --- Glue database
aws glue get-database --name "$DB" --region "$REGION" >/dev/null 2>&1 || \
  aws glue create-database --region "$REGION" \
    --database-input "{\"Name\":\"$DB\",\"Description\":\"Cereal price forecasting lake\"}"

# --- Athena workgroup (results to our bucket, 1 GB scan cap per query)
if ! aws athena get-work-group --work-group "$WG" --region "$REGION" >/dev/null 2>&1; then
  aws athena create-work-group --region "$REGION" --name "$WG" --configuration \
    "ResultConfiguration={OutputLocation=s3://$CEREAL_BUCKET/athena-results/},EnforceWorkGroupConfiguration=true,BytesScannedCutoffPerQuery=1073741824,PublishCloudWatchMetricsEnabled=false"
fi

# --- Optional budget alert
if [ -n "${BUDGET_EMAIL:-}" ]; then
  aws budgets create-budget --account-id "$ACCOUNT" \
    --budget '{"BudgetName":"cereal-forecast-5usd","BudgetLimit":{"Amount":"5","Unit":"USD"},"TimeUnit":"MONTHLY","BudgetType":"COST"}' \
    --notifications-with-subscribers "[{\"Notification\":{\"NotificationType\":\"ACTUAL\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":80},\"Subscribers\":[{\"SubscriptionType\":\"EMAIL\",\"Address\":\"$BUDGET_EMAIL\"}]}]" \
    2>/dev/null || echo "budget already exists (skipped)"
fi

echo
echo "Done. Add these to your environment (or config.yaml):"
echo "  export CEREAL_MODE=aws"
echo "  export CEREAL_BUCKET=$CEREAL_BUCKET"
echo "  export AWS_REGION=$REGION"
echo "  export CEREAL_ATHENA_OUTPUT=s3://$CEREAL_BUCKET/athena-results/"
