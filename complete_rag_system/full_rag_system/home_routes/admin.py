from django.contrib import admin
from .models import user_profile, user_prompts, metrics, token_abuse, potential_injections, knowledge_base_absent


@admin.register(user_profile)
class AdminUserProfile(admin.ModelAdmin):
    list_display = ('user_id', 'browser_used')
    search_fields = ('user_id', )


@admin.register(user_prompts)
class AdminUserPrompts(admin.ModelAdmin):
    list_display = ('prompt_id', 'status', 'user_prompt',
                    'injectors', 'errors', 'llm_response', 'total_request', 'created_at')
    search_fields = ('prompt_id', 'llm_response', 'user_prompt')
    list_filter = ('prompt_id', 'llm_response')


@admin.register(token_abuse)
class AdminToken_Abuse(admin.ModelAdmin):
    list_display = ('abuse_id', 'prompt', 'abuse_count',
                    'token_count', 'created_at')
    search_fields = ('abuse_id', 'prompt')
    list_filter = ('created_at',)


@admin.register(potential_injections)
class AdminPotential_Injectors(admin.ModelAdmin):
    list_display = ('injector_id', 'user_prompt', 'injectors', 'created_at')
    search_fields = ('injector_id', 'user_prompt', 'injectors')
    list_filter = ('created_at',)


@admin.register(knowledge_base_absent)
class AdminKnowledge_base_absent(admin.ModelAdmin):
    list_display = ('absent_id', 'prompt', 'llm_response', 'created_at')
    search_fields = ('absent_id', 'prompt', 'llm_response')
    list_filter = ('created_at',)


@admin.register(metrics)
class AdminMetrics(admin.ModelAdmin):
    list_display = ('metrics_id', 'token_input', 'token_output',
                    'latency', 'model_used', 'retry_count', 'created_at')
    search_fields = ('metrics_id', 'created_at', 'latency')
    list_filter = ('created_at',)
