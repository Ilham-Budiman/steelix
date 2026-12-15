#!/bin/bash
# ==============================================================================
# Skrip Otomasi Deployment AgriCloud Monitor ke Microsoft Azure
# Memenuhi Komponen Wajib: Virtualization, Cloud Storage, & Azure Subscription
# ==============================================================================

set -e

RESOURCE_GROUP="rg-agricloud-smart-farming"
LOCATION="southeastasia"
STORAGE_ACCOUNT="agricloudstor$RANDOM"
CONTAINER_NAME="agricloud-assets"
APP_PLAN="plan-agricloud-linux"
WEB_APP_NAME="agricloud-monitor-$RANDOM"

echo "1. Login ke Microsoft Azure..."
az account show > /dev/null 2>&1 || az login

echo "2. Membuat Azure Resource Group ($RESOURCE_GROUP)..."
az group create --name $RESOURCE_GROUP --location $LOCATION

echo "3. Membuat Azure Storage Account & Blob Container ($STORAGE_ACCOUNT)..."
az storage account create   --name $STORAGE_ACCOUNT   --resource-group $RESOURCE_GROUP   --location $LOCATION   --sku Standard_LRS

CONN_STR=$(az storage account show-connection-string   --name $STORAGE_ACCOUNT   --resource-group $RESOURCE_GROUP   --query connectionString -o tsv)

az storage container create   --name $CONTAINER_NAME   --connection-string "$CONN_STR"

echo "4. Membuat Azure App Service Plan (Linux) & Web App ($WEB_APP_NAME)..."
az appservice plan create   --name $APP_PLAN   --resource-group $RESOURCE_GROUP   --sku B1   --is-linux

az webapp create   --resource-group $RESOURCE_GROUP   --plan $APP_PLAN   --name $WEB_APP_NAME   --runtime "PYTHON:3.11"

echo "5. Mengatur Environment Variables & Azure Storage Connection String..."
az webapp config appsettings set   --resource-group $RESOURCE_GROUP   --name $WEB_APP_NAME   --settings     AZURE_RESOURCE_GROUP=$RESOURCE_GROUP     AZURE_REGION=$LOCATION     AZURE_STORAGE_CONNECTION_STRING="$CONN_STR"     AZURE_STORAGE_CONTAINER=$CONTAINER_NAME     SCM_DO_BUILD_DURING_DEPLOYMENT=true

echo "6. Deploy Source Code ke Azure App Service..."
az webapp up   --resource-group $RESOURCE_GROUP   --name $WEB_APP_NAME   --runtime "PYTHON:3.11"

echo "=============================================================================="
echo "DEPLOYMENT SELESAI!"
echo "URL Aplikasi Publik : https://$WEB_APP_NAME.azurewebsites.net"
echo "Azure Storage       : $STORAGE_ACCOUNT (Container: $CONTAINER_NAME)"
echo "=============================================================================="
