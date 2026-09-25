import uuid
from django.db import models
from django.utils import timezone
# Create your models here.


class user_profile(models.Model):
    user_id = models.UUIDField(
        primary_key=True,
        default=uuid.uuid4,
        editable=False
    )
    browser_used = models.CharField(max_length=20)


class user_prompts(models.Model):
    prompt_id = models.ForeignKey(
        "user_profile",
        on_delete=models.PROTECT,
        to_field="user_id",
        related_name="user_prompts"
    )
    status = models.BooleanField(default=False)
    user_prompt = models.CharField(max_length=1000)
    injectors = models.CharField(max_length=1000, null=True)
    errors = models.CharField(max_length=1000)
    llm_response = models.CharField(max_length=2000)
    total_request = models.IntegerField(default=0)
    created_at = models.DateTimeField(default=timezone.now)


class potential_injections(models.Model):
    injector_id = models.ForeignKey(
        "user_profile",
        on_delete=models.PROTECT,
        to_field="user_id",
        related_name="injectors"
    )
    status = models.BooleanField(default=False)
    user_prompt = models.CharField(max_length=1000, null=True)
    injectors = models.CharField(max_length=1000)
    created_at = models.DateTimeField(default=timezone.now)


class token_abuse(models.Model):
    abuse_id = models.ForeignKey(
        "user_profile",
        on_delete=models.PROTECT,
        to_field="user_id",
        related_name="token_abuse"
    )
    prompt = models.CharField(max_length=3000)
    abuse_count = models.IntegerField(default=0)
    token_count = models.IntegerField(default=0)
    created_at = models.DateTimeField(default=timezone.now)


class knowledge_base_absent(models.Model):
    absent_id = models.ForeignKey(
        "user_profile",
        on_delete=models.PROTECT,
        to_field="user_id",
        related_name="knowledge_base_absent"
    )
    prompt = models.CharField(max_length=3000)
    llm_response = models.CharField(max_length=3000)
    created_at = models.DateTimeField(default=timezone.now)


class metrics(models.Model):
    metrics_id = models.ForeignKey(
        "user_profile",
        on_delete=models.PROTECT,
        to_field="user_id",
        related_name="metrics"
    )
    token_input = models.IntegerField(default=0)
    token_output = models.IntegerField(default=0)
    latency = models.CharField(max_length=20)
    model_used = models.CharField(max_length=20)
    retry_count = models.CharField(max_length=20)
    created_at = models.DateTimeField(default=timezone.now)
